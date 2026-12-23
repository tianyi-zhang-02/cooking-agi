"""Reading times and read status. One count (build.reading_minutes) gives a note's minutes on its topic
page row and in its head; it skips markup but not the words after a "<" in maths. The note's own
Reading time line does not set the number, except that a line with no number keeps the head free of
minutes. Read status (static/library.js) keeps the furthest section reached, in either language."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import prep_progress

WORDS = "word " * 400            # 400 words: 1.8 minutes at 220 a minute, so 2


class CountTests(unittest.TestCase):
    def test_the_rates_stay(self):
        self.assertEqual(build.reading_minutes("word " * 220), 1)
        self.assertEqual(build.reading_minutes("word " * 221), 2)
        self.assertEqual(build.reading_minutes("字" * 840), 2)
        self.assertEqual(build.reading_minutes("字" * 841), 3)
        self.assertEqual(build.reading_minutes(""), 1)

    def test_text_after_a_less_than_sign_in_maths_is_read(self):
        # the old pattern took "<\eta<2$ … >" for one tag and dropped everything up to the quote
        for maths in (r"$0<\eta<2$", r"$x<y$", r"$$\sum_{i<j} a_i$$", r"\(a<b\)", "`i < n`"):
            with self.subTest(maths=maths):
                text = f"The interval {maths} holds.\n\n{WORDS}{WORDS}\n\n> a quoted line"
                self.assertEqual(build.reading_minutes(text), build.reading_minutes(text.replace("<", " ")))
                self.assertGreaterEqual(build.reading_minutes(text), 4)

    def test_maths_counts_as_text(self):
        formula = "$" + "+".join(f"a_{i}" for i in range(60)) + "$"
        self.assertEqual(build.reading_minutes(WORDS), 2)
        self.assertEqual(build.reading_minutes(WORDS + formula), 3)

    def test_markup_and_addresses_are_not_read(self):
        markup = ("<!-- widget:step-adamw-l2 -->\n"
                  '<div class="technology-tree" data-technology-tree markdown="1">\n<p class="lead">\n'
                  "![a figure](figures/loss-curve-with-a-long-name.svg)\n"
                  "[Muon](muon.en.md) https://example.com/a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p\n"
                  "</p></div>\n")
        self.assertEqual(build.reading_minutes(WORDS + markup), 2)

    def test_code_is_read_at_half_speed(self):
        backticks = "\n\n```python\n" + "step = lr * grad + w\n" * 55 + "```\n"   # 220 names
        tildes = "\n\n~~~json\n" + '{"key": 1} ' * 110 + "\n~~~\n"           # 220 names and numbers
        self.assertEqual(build.reading_minutes(WORDS + backticks), 4)
        self.assertEqual(build.reading_minutes(WORDS + tildes), 4)

    def test_the_reading_time_line_does_not_set_the_number(self):
        for line in ("> Reading time: ~45 min · Last reviewed: 2026-10", "> 阅读时间：约 45 分钟 · 最近审阅：2026-10",
                     "> Reading time: about 1 minute · Last reviewed: 2026-10"):
            with self.subTest(line=line):
                self.assertEqual(build.reading_minutes(f"# Title\n\n{line}\n\n{WORDS}"), 2)
                self.assertFalse(build.self_paced(f"# Title\n\n{line}\n\n{WORDS}"))

    def test_a_line_without_a_number_is_honoured(self):
        for line in ("> Reading time: explore at your own pace · Last reviewed: 2026-10",
                     "> 阅读时间：按需探索 · 最近审阅：2026-10", "> 阅读时间：按需 · 最近审阅：2026-11"):
            with self.subTest(line=line):
                self.assertTrue(build.self_paced(f"# Title\n\n{line}\n\n{WORDS}"))
        self.assertFalse(build.self_paced(WORDS))


class NotePageTests(unittest.TestCase):
    NOTES = ("00-foundations/deep-dives/optimizers.md",      # maths with "<", code, a step widget
             "00-foundations/pytorch/autograd.md",           # mostly code
             "learn/technology-timeline.md")                 # "explore at your own pace"

    @classmethod
    def setUpClass(cls):
        cls.pages, _ = build.discover(build.load_nav())
        cls.known = {page.url for page in cls.pages}
        cls.topic_of = {build.note_source(pair["zh"]): topic["id"] for topic in build.topic_tree()
                        for group in topic["groups"] for pair in group["pairs"]}

    def built(self, note, language):
        page = build.BY_SRC[note][language]
        build.build_page(page, [], "tianyi-zhang-02/cooking-agi", self.known)
        return page

    def test_optimizers_no_longer_loses_its_middle(self):
        for language in ("zh", "en"):
            with self.subTest(language=language):
                self.assertGreaterEqual(build.estimate_minutes(build.BY_SRC[self.NOTES[0]][language].src), 5)

    def test_the_head_and_the_topic_row_show_one_number(self):
        for note in self.NOTES[:2]:
            for language in ("zh", "en"):
                with self.subTest(note=note, language=language):
                    page = self.built(note, language)
                    minutes = build.estimate_minutes(page.src)
                    self.assertEqual(page.read_minutes, minutes)
                    self.assertIn(f"约 {minutes} 分钟" if language == "zh" else f"{minutes} min read",
                                  build.page_header_html(page))
                    topic = build.topic_page_of(page, self.topic_of[note])
                    row = re.search(rf'<li class="topic-row[^"]*" data-topic-row data-progress-id="{prep_progress.identifier(note)}"'
                                    r'[^>]*data-minutes="(\d+)".*?<span class="topic-row-min">([^<]+)</span>',
                                    build.topic_index_html(topic), re.S)
                    self.assertIsNotNone(row)
                    self.assertEqual(int(row.group(1)), minutes)
                    self.assertEqual(row.group(2), f"{minutes} 分钟" if language == "zh" else f"{minutes} min")

    def test_a_self_paced_page_shows_no_minutes(self):
        for language in ("zh", "en"):
            with self.subTest(language=language):
                page = self.built(self.NOTES[2], language)
                self.assertEqual(page.read_minutes, 0)
                header = build.page_header_html(page)
                self.assertNotRegex(header, r"\d+ min read|约 \d+ 分钟")
                self.assertRegex(header, r"Reviewed \d{4}-\d{2}" if language == "en" else r"核对 \d{4}-\d{2}")


class ReadStatusTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node is required for the read-status tests")
    def test_read_status_is_kept_and_shared_across_languages(self):
        result = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("library.test.cjs"))],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
