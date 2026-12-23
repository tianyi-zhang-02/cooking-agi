"""The agent data API (site/agent_api.py): the notes and their questions as read-only JSON."""
from pathlib import Path
import hashlib
import json
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import agent_api


class AgentApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.counts = agent_api.build(cls.out)
        api = cls.out / agent_api.API
        cls.topics = json.loads((api / "topics.json").read_text(encoding="utf-8"))
        cls.bank = json.loads((api / "bank.json").read_text(encoding="utf-8"))
        cls.notes = json.loads((api / "notes.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_and_cross_references(self):
        self.assertGreater(self.counts["notes"], 200)
        self.assertGreater(self.counts["questions"], 200)
        listed = {n["path"] for t in self.topics for n in t["notes"]}
        self.assertEqual(listed, set(self.notes))
        self.assertTrue({q["note"] for q in self.bank} <= set(self.notes))
        self.assertTrue((self.out / "llms.txt").read_text(encoding="utf-8").count("/api/v1/") >= 3)

    def test_givens_are_visible_without_changing_question_ids(self):
        self.assertEqual(agent_api.question_parts("几层？ 题设：宽度为 $d$。"), ("几层？", "题设：宽度为 $d$。"))
        self.assertEqual(agent_api.question_parts("Given: a vector."), ("Given: a vector.", ""))
        kinds = set()
        for item in self.bank:
            stem, setup = agent_api.question_parts(item["question"])
            if not setup:
                continue
            kinds.add(item["kind"])
            self.assertTrue(setup.startswith("Given: "))
            self.assertNotIn("<span", setup)
            old_key = f"{item['note']}\n{stem}".encode()
            self.assertEqual(item["id"], hashlib.sha1(old_key).hexdigest()[:8])
        self.assertTrue({"interview", "self-check"} <= kinds)

    def test_only_published_study_notes(self):
        tops = {path.split("/")[0] for path in self.notes}
        self.assertTrue(tops.isdisjoint({"career", "community", "templates", "papers", "quant"}), tops)
        self.assertTrue(all(path.endswith(".en.md") for path in self.notes))

    def test_removed_company_hiring_content_stays_out(self):
        text = "\n".join(note["text"] for note in self.notes.values())
        for phrase in ("Business Insider", "1point3acres", "一亩三分地"):
            self.assertNotIn(phrase, text)

    def test_drafts_are_flagged(self):
        # a note is a draft while its text carries the review banner; questions inherit the flag
        for path, note in self.notes.items():
            self.assertEqual(note["draft"], "Draft, pending review" in note["text"], path)
        self.assertTrue(all(q["draft"] == self.notes[q["note"]]["draft"] for q in self.bank))

    def test_no_interview_skill_is_advertised(self):
        self.assertNotIn("skills/", (self.out / "llms.txt").read_text(encoding="utf-8"))

    def test_meta_records_build_time(self):
        meta = json.loads((self.out / agent_api.API / "meta.json").read_text(encoding="utf-8"))
        self.assertRegex(meta["built"], r"^\d{4}-\d\d-\d\dT")

    def test_summary_cards_are_concepts_not_questions(self):
        concepts = [q for q in self.bank if q["kind"] == "concept"]
        self.assertTrue(concepts)
        self.assertFalse([q["question"] for q in self.bank if q["kind"] == "interview"
                          and q["question"].lower().startswith(("quick learning", "worked example"))])

    def test_note_links_match_the_site_pages(self):
        import build
        for path, note in self.notes.items():
            page = build.Page(ROOT / path, None, "en")
            self.assertEqual(note["url"], f"https://tianyi-zhang-02.github.io/cooking-agi/{page.url}")
            self.assertEqual(note["zh_url"], note["url"].removesuffix(".html") + ".zh.html")
        self.assertTrue(all(q["note_url"] == self.notes[q["note"]]["url"] for q in self.bank))

    def test_card_fields_do_not_run_together(self):
        text = self.notes["06-systems/inference-frameworks.en.md"]["text"]
        self.assertIn("Generation engine — Choose which requests run together", text)
        self.assertNotIn("engineChoose", text)

if __name__ == "__main__":
    unittest.main()
