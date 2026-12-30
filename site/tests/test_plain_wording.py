"""Round 6: the notes teach knowledge, not interview prep. Their sections are named for what they
hold ("常见问题" / "Common questions", "参考回答" / "Reference answer"), the self-check page still
finds every question after the rename, and links to the old section names still land."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))

import agent_api  # noqa: E402
import build  # noqa: E402
import interview  # noqa: E402

INTERVIEW = re.compile(r"面试|interview", re.I)
# records, not notes: the release log keeps the names sections had when they shipped
RECORDS = {"CONTENT_RELEASE_CHECKLIST.md"}


def notes():
    for path in sorted(ROOT.rglob("*.md")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.split("/")[0] in {"site", "_site", "node_modules", "templates"} or rel.startswith(".") or rel in RECORDS:
            continue
        yield rel, path.read_text(encoding="utf-8")


class PlainWordingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_nav, cls.old_sources = build.NAV.copy(), build.BY_SRC.copy()
        cls.nav = build.load_nav()
        cls.pages, cls.sections = build.discover(cls.nav)

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_sources)
        for cached in (build.bank_buckets, build.collect_bank):
            cached.__dict__.pop("cache", None)

    def test_no_heading_or_answer_label_frames_a_note_as_interview_prep(self):
        for rel, text in notes():
            # the interview list is a page about interviews (site/interview.py); notes explain the subject itself
            if rel in {interview.SOURCE, interview.SOURCE.replace(".md", ".en.md")}:
                continue
            with self.subTest(note=rel):
                for line in re.findall(r"(?m)^#{1,6} .+$", text):
                    # custom anchors ({#common-interview-questions}) are addresses and stay
                    self.assertNotRegex(re.sub(r"\{#[^}]*\}", "", line), INTERVIEW)
                self.assertNotRegex(text, r"(?m)^\*\*(面试(版)?回答|Interview answer)\*\*$")

    def test_the_question_sections_are_still_found(self):
        # the floor is the count before the rename (2026-11-30), less one duplicate "how to choose" question
        # dropped when after-rlhf folded into after-ppo (2026-12-02); new questions only raise it
        for language in ("zh", "en"):
            with self.subTest(language=language):
                questions, answered = build.bank_counts(language)
                self.assertGreaterEqual(questions, 267)
                self.assertGreaterEqual(answered, 140)
        self.assertEqual(build.bank_counts("zh"), build.bank_counts("en"))
        for head in ("## 常见问题", "## Common questions"):
            self.assertRegex(head, agent_api.QA_HEADING)

    def test_a_renamed_section_keeps_its_old_targets(self):
        for language, source in (("zh", "12-infra/review.md"), ("en", "12-infra/review.en.md")):
            with self.subTest(language=language):
                page = build.BY_SRC["12-infra/review.md"][language]
                build.build_page(page, [], self.nav["site"]["repo"], {p.url for p in self.pages})
                # the stable #interview target sits right before the Q&A heading
                self.assertRegex(page.body, r'<a id="interview"></a><h2 id="[^"]+">(常见问题|Common questions)</h2>')
                if language == "en":   # the heading's old slug is kept by a span before it
                    self.assertIn('<span id="interview-questions"></span>', page.body)
                    self.assertIn('<h2 id="common-questions">', page.body)

    def test_self_check_page_counts_questions_and_uses_the_lab_buttons(self):
        for language in ("zh", "en"):
            with self.subTest(language=language):
                page = build.BY_SRC[build.QUESTION_BANK][language]
                build.build_page(page, [], self.nav["site"]["repo"], {p.url for p in self.pages})
                head = build.page_header_html(page)
                meta = re.search(r'<div class="head-meta">(.*?)<div class="note-tools', head, re.S).group(1)
                self.assertIn(build.bank_meta(language), meta)
                self.assertNotRegex(meta, r"分钟|min read")
                self.assertNotIn('class="qb-count"', page.body)
                self.assertIn('class="lab-btn is-primary qb-random"', page.body)
                self.assertIn('class="lab-seg qb-show"', page.body)
                self.assertEqual(len(re.findall(r'<button type="button" class="lab-btn" data-qb-show=', page.body)), 3)
                self.assertEqual(len(re.findall(r'class="qb-all"', page.body)), 2)
                # a track with stops but no questions yet sends the reader to the track
                empty = re.findall(r'<a class="qb-empty" href="[^"]*index(?:\.zh)?\.html#track-([\w-]+)"', page.body)
                stopped = {zone["id"] for zone in self.nav["zone"] if zone.get("stops")}
                expected = [b["id"] for b in build.bank_buckets(language) if not b["rows"] and b["id"] in stopped]
                self.assertEqual(empty, expected)
                self.assertIn("先读这条线" if language == "zh" else "read the track", page.body)


if __name__ == "__main__":
    unittest.main()
