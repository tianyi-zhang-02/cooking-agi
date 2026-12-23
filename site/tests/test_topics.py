"""The note catalogue's topics (round 10): every note is in exactly one topic, every topic has its page
in both languages, the rules in topics.toml point at notes that exist, and the sidebar, the note head
and the home page all read the same topics."""
from pathlib import Path
import html
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import topics

ROOT = Path(__file__).resolve().parents[2]


class TopicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages, cls.sections = build.discover(build.load_nav())
        cls.tree = build.topic_tree()
        cls.notes = [build.note_source(pair["zh"]) for section in cls.sections for pair in section["pages"]]

    def test_every_note_is_in_one_topic_or_is_a_site_page(self):
        self.assertEqual(topics.unassigned(self.sections, build.note_source), [])
        listed = [build.note_source(pair["zh"]) for topic in self.tree for group in topic["groups"] for pair in group["pairs"]]
        self.assertEqual(len(listed), len(set(listed)))
        site = [note for note in self.notes if topics.is_site_page(note)]
        self.assertEqual(len(listed) + len(site), len(self.notes))
        self.assertGreater(len(listed), 250)

    def test_eleven_topics_each_with_its_page_in_both_languages(self):
        self.assertEqual(len(self.tree), 11)
        for topic in self.tree:
            with self.subTest(topic=topic["id"]):
                self.assertTrue((ROOT / "topics" / f"{topic['id']}.md").is_file())
                self.assertTrue((ROOT / "topics" / f"{topic['id']}.en.md").is_file())
                self.assertIn("<!-- widget:topic-index -->", (ROOT / "topics" / f"{topic['id']}.md").read_text(encoding="utf-8"))
                self.assertGreater(topic["count"], 5)
                self.assertTrue(topic["summary_zh"] and topic["summary_en"])

    def test_the_rules_point_at_notes_and_folders_that_exist(self):
        notes = set(self.notes)
        for topic in topics.TOPICS:
            rules = [topic] + topic.get("group", [])
            for rule in rules:
                for note in rule.get("notes", []):
                    with self.subTest(topic=topic["id"], note=note):
                        self.assertIn(note, notes)
                        self.assertEqual(topics.topic_of(note), topic["id"])
                for folder in rule.get("folders", []):
                    with self.subTest(topic=topic["id"], folder=folder):
                        self.assertTrue(any(note.startswith(folder.rstrip("/") + "/") for note in notes), folder)
        for note in topics.DATA.get("start", []):
            self.assertIn(note, notes)

    def test_every_note_sits_in_a_named_group_with_its_line(self):
        for topic in self.tree:
            for group in topic["groups"]:
                with self.subTest(topic=topic["id"], group=group["zh"]):
                    self.assertTrue(group["line_zh"] and group["line_en"])   # no note falls back to a section group
        # a group lists its notes in reading order: the overview of one training step comes first
        basics = next(topic for topic in self.tree if topic["id"] == "basics")
        step = next(group for group in basics["groups"] if group["en"] == "What one training step does")
        self.assertEqual(build.note_source(step["pairs"][0]["zh"]), "00-foundations/deep-dives/training-step.md")

    def test_a_topic_page_says_what_each_group_covers(self):
        for language in ("zh", "en"):
            with self.subTest(language=language):
                page = build.BY_SRC["topics/inference.md"][language]
                index = build.topic_index_html(page)
                first = next(topic for topic in self.tree if topic["id"] == "inference")["groups"][0]
                self.assertIn(f'<p class="topic-group-line">{first["line_" + language]}</p>', index)

    def test_the_sidebar_lists_every_note_once_under_its_topic(self):
        page = build.BY_SRC["00-foundations/core/multi-head-attention.md"]["zh"]
        side = build.sidebar_html(page, self.sections, build.NAV.get("group", []))
        self.assertEqual(side.count('class="lib-topic"'), 11)
        listed = re.findall(r'data-note="([^"]+)"', side)
        self.assertEqual(len(listed), len(set(listed)))
        self.assertEqual(len(listed), sum(topic["count"] for topic in self.tree))
        # the note's own topic and group are open, and it is the active link
        self.assertRegex(side, r'data-grp="topic-transformer" open')
        self.assertIn('aria-current="page"', side)
        for view in ("topics", "recent", "saved"):
            self.assertIn(f'data-lib-view="{view}"', side)
        # no "Current note / Collapse others" row: the tree opens on the current note by itself (sidebar.js)
        self.assertNotIn("data-side-current", side)
        self.assertNotIn("data-side-collapse", side)

    def test_topic_rows_show_an_icon_and_a_short_name_with_the_full_one_as_title(self):
        page = build.BY_SRC["00-foundations/core/multi-head-attention.md"]["zh"]
        for language in ("zh", "en"):
            with self.subTest(language=language):
                side = build.sidebar_html(build.BY_SRC["00-foundations/core/multi-head-attention.md"][language], self.sections, [])
                rows = re.findall(r'<li class="lib-topic" data-topic="([^"]+)".*?<summary>(.*?)</summary>', side)
                self.assertEqual([key for key, _ in rows], [topic["id"] for topic in topics.TOPICS])
                for key, summary in rows:
                    topic = topics.BY_ID[key]
                    self.assertTrue(summary.startswith('<svg class="lib-glyph"'), key)
                    self.assertIn(build.TOPIC_GLYPHS[key], summary)
                    link = re.search(r'<a class="lib-topic-link" href="[^"]+" title="([^"]+)"[^>]*>([^<]+)</a>', summary)
                    self.assertEqual(html.unescape(link.group(1)), topic[language], key)
                    self.assertEqual(html.unescape(link.group(2)), topic["short_" + language], key)
                    self.assertLessEqual(len(topic["short_" + language]), len(topic[language]))
        self.assertEqual(set(build.TOPIC_GLYPHS), set(topics.BY_ID))    # one icon per topic, kept in one place
        self.assertEqual(topics.missing_short_names(topics.TOPICS), [])
        self.assertEqual(topics.missing_short_names([{"id": "new", "short_zh": "新", "short_en": " "}]), ["new: short_en"])
        self.assertIn('title="一层里的部件"', build.sidebar_html(page, self.sections, []))   # a group's name stays whole in its title

    def test_self_check_sidebar_matches_the_bank_in_both_languages(self):
        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                side = build.practice_sidebar(lang)
                choices = re.findall(r'data-check-choice="([^"]+)".*?class="lib-count">(\d+)', side)
                counts = {key: int(count) for key, count in choices}
                self.assertEqual(len(choices), len(counts))
                self.assertEqual(counts.pop("all"), build.bank_counts(lang)[0])
                self.assertEqual(counts, build.practice_counts(lang))
                for bucket in build.bank_buckets(lang):
                    if bucket["rows"]:
                        self.assertIn(f'href="#q-{bucket["id"]}"', side)

    def test_every_topic_note_has_its_own_bilingual_check(self):
        expected = {build.note_source(pair["zh"]) for topic in self.tree
                    for group in topic["groups"] for pair in group["pairs"]}
        self.assertEqual(set(build.study_edition.checks()), expected)
        for lang in ("zh", "en"):
            bucket = next(group for group in build.bank_buckets(lang) if group["id"] == "quick")
            self.assertCountEqual([row["note"] for row in bucket["rows"]], expected)
            self.assertEqual(len({row["q"].casefold() for row in bucket["rows"]}), len(expected))
            for row in bucket["rows"]:
                with self.subTest(note=row["note"], lang=lang):
                    check = build.study_edition.checks()[row["note"]][lang]
                    self.assertTrue(row["quick"])
                    self.assertEqual(build.practice_scope(row["page"]), build.prep_progress.identifier(row["note"]))
                    self.assertTrue(check.question.endswith(("?", "？")))
                    self.assertNotIn("#", check.anchor)
                    if lang == "en":
                        self.assertNotRegex(" ".join(check), "[一-鿿]")

    def test_interview_sets_pair_the_same_questions_across_languages(self):
        coverage = {}
        for lang in ("zh", "en"):
            buckets = build.bank_buckets(lang)
            plan, assignments = build.practice_plan(buckets, lang)
            self.assertEqual(set(plan), {"core", "focus"})
            self.assertEqual(plan["core"][0]["id"], "attention")
            ids = [unit["id"] for units in plan.values() for unit in units]
            self.assertEqual(len(ids), len(set(ids)))
            rows = [row for bucket in buckets for row in bucket["rows"]]
            coverage[lang] = [(row["note"], assignments.get(row["q"])) for row in rows]
            core = [entry for entry in assignments.values() if entry[0] == "core"]
            self.assertTrue(0 < len(core) <= 30)
            self.assertLess(len(assignments), len(rows))
            markup = build.question_bank_md(build.BY_SRC[build.QUESTION_BANK][lang])
            for key in ["core", "focus", "extra", "all"] + ["set-" + name for name in ids]:
                self.assertEqual(markup.count(f'id="practice-{key}"'), 1)
        self.assertEqual(coverage["zh"], coverage["en"])

    def test_givens_match_between_languages_and_survive_rendering(self):
        coverage = {}
        for lang in ("zh", "en"):
            rows = [row for bucket in build.bank_buckets(lang) for row in bucket["rows"]]
            coverage[lang] = [(row["note"], index) for index, row in enumerate(rows)
                              if build.agent_api.question_parts(row["q"])[1]]
            bank = build.question_bank_md(build.BY_SRC[build.QUESTION_BANK][lang])
            marker = "题设：" if lang == "zh" else "Given: "
            self.assertEqual(bank.count(f'<span class="qa-given">{marker}'), len(coverage[lang]))
            note = "00-foundations/core/multi-head-attention.md"
            mha = [build.agent_api.question_parts(row["q"])[1] for row in rows if row["note"] == note]
            self.assertTrue(any(all(symbol in setup for symbol in ("$n$", "$d$", "$B$", "$h$")) for setup in mha))
        self.assertEqual(coverage["zh"], coverage["en"])

    def test_a_note_head_names_its_topic_and_links_the_topic_page(self):
        page = build.BY_SRC["00-foundations/core/multi-head-attention.md"]["zh"]
        head = build.page_header_html(page)
        self.assertIn("Transformer 与模型结构", head)
        self.assertIn('href="../../topics/transformer.zh.html"', head)
        self.assertIn("data-side-save", head)
        self.assertNotIn("article-kicker", head)
        english = build.BY_SRC["00-foundations/core/multi-head-attention.md"]["en"]
        self.assertIn("Transformers and architecture", build.page_header_html(english))

    def test_a_note_ends_with_its_neighbours_in_the_topic(self):
        page = build.BY_SRC["00-foundations/core/multi-head-attention.md"]["zh"]
        end = build.page_nav_html(page)
        self.assertIn("page-turn-prev", end)
        self.assertIn("page-turn-next", end)
        self.assertIn("topics/transformer.zh.html", end)

    def test_search_results_say_the_topic(self):
        page = build.BY_SRC["00-foundations/core/multi-head-attention.md"]["zh"]
        self.assertTrue(build.search_place(page).startswith("Transformer 与模型结构"))
        self.assertEqual(build.search_place(build.BY_SRC["learn/self-check.md"]["zh"]), "")


if __name__ == "__main__":
    unittest.main()
