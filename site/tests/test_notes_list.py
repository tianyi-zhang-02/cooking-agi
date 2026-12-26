import re
import sys
import unittest
from pathlib import Path
from urllib.parse import urljoin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build
import prep_progress
import study_plans
import topics


class NotesListTests(unittest.TestCase):
    """The All notes list at topics/ (notes_list.py, build.topic_catalog_html): every note once, in group order,
    with what it answers; the old anchors still land on it; the progress card carries the first study plan."""

    @classmethod
    def setUpClass(cls):
        cls.pages, _ = build.discover(build.load_nav())
        cls.known = {page.url for page in cls.pages}
        cls.shelves = build.home_data()["shelf"]
        cls.tree = {topic["id"]: topic for topic in build.topic_tree()}
        cls.order = [key for shelf in cls.shelves for key in shelf["topics"]]
        cls.lists = {}
        for lang in ("zh", "en"):
            page = build.BY_SRC["topics/README.md"][lang]
            cls.lists[lang] = (page, build.rewrite_links(build.topic_catalog_html(page), page, "owner/repo", cls.known))

    def rows(self, markup):
        return re.findall(r'<li class="nl-row" data-note-row data-progress-id="([^"]+)" data-topic="([^"]+)" '
                          r'data-group="([^"]+)"(?: data-deep-of="([^"]+)")?><a class="nl-link" href="([^"]+)">(.*?)</li>', markup)

    def test_every_topic_note_is_listed_once_in_group_order(self):
        notes = [build.note_source(target) for key in self.order for target in build.topic_notes(self.tree[key], "zh")]
        group = {key: shelf["id"] for shelf in self.shelves for key in shelf["topics"]}
        for lang, (page, markup) in self.lists.items():
            with self.subTest(lang=lang):
                rows = self.rows(markup)
                self.assertEqual([row[0] for row in rows], [prep_progress.identifier(note) for note in notes])
                self.assertEqual(len(rows), sum(topic["count"] for topic in self.tree.values()))
                self.assertEqual(re.findall(r'<section class="nl-topic" id="topic-([\w-]+)"', markup), self.order)
                self.assertTrue(all(row[2] == group[row[1]] for row in rows))
                # each row opens its note in the page's language
                for (_, _, _, _, href, _), note in zip(rows, notes):
                    pair = build.BY_SRC[note]
                    self.assertEqual(urljoin(page.url, href), (pair.get(lang) or pair["zh"]).url)

    def test_every_row_says_what_the_note_answers_and_how_long_it_takes(self):
        for lang, (_, markup) in self.lists.items():
            with self.subTest(lang=lang):
                rows = self.rows(markup)
                questions = [re.search(r'<span class="nl-q">(.*?)</span>', row[5]).group(1) for row in rows]
                self.assertTrue(all(question.strip() for question in questions))
                minutes = [re.search(r'<span class="nl-min">(\d+) (?:min|分钟)</span>', row[5]) for row in rows]
                self.assertTrue(all(minutes))

    def test_deep_dives_follow_their_core_note_and_stay_folded(self):
        for lang, (_, markup) in self.lists.items():
            with self.subTest(lang=lang):
                rows = self.rows(markup)
                seen, core = set(), {row[0] for row in rows if not row[3]}
                for row in rows:
                    if row[3]:
                        self.assertIn(row[3], seen, "a deep dive comes after the core note it extends")
                        self.assertIn(row[3], core)
                    seen.add(row[0])
                folded = sum(1 for row in rows if row[3])
                self.assertEqual(folded, sum(1 for key in self.tree for target in build.topic_notes(self.tree[key], "zh")
                                             if topics.parent_of(build.note_source(target))))
                # the page opens on the core notes: the count and the status total say how many
                self.assertIn(f'data-notes-count="all">{len(core)}<', markup)
                css = (build.SITE / "static/notes-list.css").read_text(encoding="utf-8")
                self.assertIn(".notes-list:not(:has([data-notes-deep]:checked)) .nl-row[data-deep-of] {display:none}", css)

    def test_old_addresses_land_on_the_list(self):
        for lang, (_, markup) in self.lists.items():
            with self.subTest(lang=lang):
                for shelf in self.shelves:     # the home's group links: topics/README.md#shelf-<id>
                    self.assertIn(f'id="shelf-{shelf["id"]}"', markup)
                for key in self.order:         # Back to topics on the self-check page: topics/index.html#topic-<id>
                    self.assertIn(f'id="topic-{key}"', markup)
        self.assertIn('"#topic-" + key', (build.SITE / "static/study-desk.js").read_text(encoding="utf-8"))

    def test_the_progress_card_counts_every_note_and_carries_the_first_plan(self):
        plan = build.checked_plans()[0]
        notes = study_plans.notes(plan)
        for lang, (page, markup) in self.lists.items():
            with self.subTest(lang=lang):
                rows = self.rows(markup)
                self.assertIn(f'--columns:{-(-len(rows) // 7)}', markup)
                block = markup[markup.index(f'data-study-plan="{plan["id"]}"'):]
                self.assertEqual(re.findall(r'data-plan-row data-progress-id="([^"]+)"', block),
                                 [prep_progress.identifier(note) for note in notes])
                go = re.search(r'class="nl-plan-go" href="([^"]+)" data-plan-go', block).group(1)
                self.assertEqual(urljoin(page.url, go), build.BY_SRC[notes[0]][lang].url + f'?plan={plan["id"]}')

    def test_the_list_draws_its_own_head_and_brings_its_own_styles(self):
        for lang, (page, markup) in self.lists.items():
            with self.subTest(lang=lang):
                self.assertEqual(build.page_header_html(page), "")
                self.assertEqual(markup.count("<h1"), 1)
                self.assertIn("全部笔记" if lang == "zh" else "All notes", page.title)
        template = (build.SITE / "template.html").read_text(encoding="utf-8")
        self.assertIn('<!-- if:data-notes-list --><link rel="stylesheet" href="{{prefix}}static/notes-list.css', template)
        css = (build.SITE / "static/notes-list.css").read_text(encoding="utf-8")
        for shelf in self.shelves:     # each group has its colour on both themes
            self.assertIn(f'[data-group="{shelf["id"]}"] {{--g:var(--g-{shelf["id"]})}}', css)
            self.assertEqual(len(re.findall(rf'--g-{shelf["id"]}:#[0-9A-Fa-f]{{6}}', css)), 2)


if __name__ == "__main__":
    unittest.main()
