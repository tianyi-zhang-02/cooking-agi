"""Each note's one line (site/summaries.toml): it belongs to a note in a topic, comes in both languages,
fits one row of a topic page, and says what the note works out rather than restating its title or
announcing itself. Topic pages and search show it in place of the note's first sentence."""
from pathlib import Path
import re
import sys
import unicodedata
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build


def width(text):
    """Display width: a Chinese character takes two columns."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build.discover(build.load_nav())
        cls.lines = build.written_summaries()
        cls.notes = {build.note_source(pair["zh"]): pair
                     for topic in build.topic_tree() for group in topic["groups"] for pair in group["pairs"]}

    def test_every_line_belongs_to_a_note_in_a_topic(self):
        for note in self.lines:
            with self.subTest(note=note):
                self.assertIn(note, self.notes)

    def test_every_note_in_a_topic_has_a_line(self):
        self.assertEqual(sorted(set(self.notes) - set(self.lines)), [])

    def test_each_line_comes_in_both_languages_and_fits_one_row(self):
        for note, line in self.lines.items():
            with self.subTest(note=note):
                self.assertEqual(set(line), {"zh", "en"})
                self.assertTrue(20 <= width(line["zh"]) <= 72, line["zh"])
                self.assertTrue(30 <= len(line["en"]) <= 85, line["en"])   # longer is cut off on iPad portrait
                for text in line.values():
                    self.assertEqual(text, text.strip())
                    self.assertNotRegex(text, r"[。．.！!]$")          # a line, not a sentence with a full stop

    def test_a_line_says_what_the_note_works_out(self):
        for note, line in self.lines.items():
            with self.subTest(note=note):
                self.assertNotRegex(line["zh"], r"^(本文|本篇|这篇|这一篇|这一部分|这里|下面|本节)")
                self.assertNotRegex(line["en"], r"^(This (note|page|article|section)|In this|We )")
                for language in ("zh", "en"):
                    page = self.notes[note].get(language) or self.notes[note]["zh"]
                    title = build.read_title(page.src)
                    self.assertNotEqual(line[language].casefold(), title.casefold())

    def test_topic_pages_and_search_show_the_written_line(self):
        note = "00-foundations/core/multi-head-attention.md"
        for language in ("zh", "en"):
            with self.subTest(language=language):
                topic_page = build.BY_SRC["topics/transformer.md"][language]
                self.assertIn(self.lines[note][language], build.topic_index_html(topic_page))
                self.assertEqual(build.summary_of(build.BY_SRC[note][language]), self.lines[note][language])
        # a note without a written line keeps its first sentence
        other = build.BY_SRC[note]["zh"]
        with mock.patch.object(build, "written_summaries", lambda: {}):
            self.assertEqual(build.summary_of(other), build.note_summary(other.src))
        script = (build.SITE / "static/search.js").read_text(encoding="utf-8")
        self.assertIn('typeof item.d === "string"', script)


if __name__ == "__main__":
    unittest.main()
