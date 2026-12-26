"""Core notes and deep dives (site/depth.toml): each deep dive sits under the core note it extends, in the same
group. Topic pages and the sidebar list core notes first and fold deep dives under them; a core note ends with
its deep dives, and a deep dive's head names its core note."""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import prep_progress
import topics


class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages, cls.sections = build.discover(build.load_nav())
        cls.tree = build.topic_tree()
        cls.group_of = {build.note_source(pair["zh"]): (topic["id"], group["zh"])
                        for topic in cls.tree for group in topic["groups"] for pair in group["pairs"]}

    def test_core_note_does_not_open_its_optional_sidebar_list_on_first_visit(self):
        for language in ('zh', 'en'):
            page = build.BY_SRC['00-foundations/deep-dives/position-and-context.md'][language]
            side = build.sidebar_html(page, self.sections, build.NAV.get('group', []))
            key = prep_progress.identifier('00-foundations/deep-dives/position-and-context.md')
            self.assertIn(f'<details class="lib-deep" data-grp="deep-{key}">', side)
            self.assertEqual(topics.parent_of('00-foundations/deep-dives/latent-and-sparse-attention.md'),
                             '00-foundations/deep-dives/position-and-context.md')

    def test_each_deep_dive_sits_under_a_core_note_of_its_group(self):
        seen = set()
        for parent, entry in topics.DEPTH.items():
            with self.subTest(parent=parent):
                self.assertIn(parent, self.group_of)
                self.assertIsNone(topics.parent_of(parent))          # one level: a core note is never itself deep
                for child in entry["deep"]:
                    self.assertNotIn(child, seen)
                    seen.add(child)
                    self.assertEqual(self.group_of.get(child), self.group_of[parent], child)
        for topic in self.tree:
            for group in topic["groups"]:
                with self.subTest(group=group["zh"]):
                    self.assertTrue(any(topics.parent_of(build.note_source(pair["zh"])) is None for pair in group["pairs"]))

    def test_a_deep_dive_follows_its_core_note_in_reading_order(self):
        for topic in self.tree:
            for group in topic["groups"]:
                keys = [build.note_source(pair["zh"]) for pair in group["pairs"]]
                for i, key in enumerate(keys):
                    parent = topics.parent_of(key)
                    if parent:
                        with self.subTest(note=key):
                            between = keys[keys.index(parent) + 1:i]
                            self.assertTrue(all(topics.parent_of(other) == parent for other in between))

    def test_pretraining_starts_with_the_three_notes_linked_in_each_intro(self):
        topic = next(entry for entry in self.tree if entry["id"] == "pretraining")
        first_group = topic["groups"][0]
        expected = ["00-foundations/deep-dives/language-model-objective.md",
                    "00-foundations/deep-dives/pretraining-pipeline.md", "learn/pretraining/README.md"]
        core = [build.note_source(pair["zh"]) for pair in first_group["pairs"]
                if not topics.parent_of(build.note_source(pair["zh"]))]
        self.assertEqual(core, expected)
        for suffix in (".md", ".en.md"):
            with self.subTest(suffix=suffix):
                intro = (Path(__file__).resolve().parents[2] / "topics" / ("pretraining" + suffix)).read_text()
                links = re.findall(r"^\d+\. \[[^\]]+\]\(\.\./([^#)]+)(?:#[^)]*)?\)", intro, re.M)
                self.assertEqual(links, [path.removesuffix(".md") + suffix for path in core])

    def test_worked_routes_match_the_first_core_group_in_both_languages(self):
        root = Path(__file__).resolve().parents[2]
        for topic, track, folder, names in [
            ("multimodal", "vision", "03-multimodal-learning", ("vit", "clip", "vision-to-language")),
            ("agents", "search", "04-search", ("tfidf-and-bm25", "dual-encoder", "hybrid-and-reranking")),
        ]:
            group = next(entry for entry in self.tree if entry["id"] == topic)["groups"][0]
            cores = [build.note_source(pair["zh"]) for pair in group["pairs"]
                     if not topics.parent_of(build.note_source(pair["zh"]))]
            stops = next(zone["stops"] for zone in build.NAV["zone"] if zone["id"] == track)
            self.assertEqual(cores, [f"{folder}/{name}.md" for name in names])
            self.assertEqual(cores, [stop["note"] for stop in stops[:len(cores)]])
            for suffix in (".md", ".en.md"):
                with self.subTest(topic=topic, edition=suffix):
                    intro = (root / "topics" / (topic + suffix)).read_text()
                    links = re.findall(r"^\d+\. \[[^\]]+\]\(\.\./([^#)]+)#([^)]*)\)", intro, re.M)
                    self.assertEqual([path for path, _ in links], [path.removesuffix(".md") + suffix for path in cores])
                    for path, anchor in links:
                        self.assertIn(f'id="{anchor}"', (root / path).read_text())

    def test_topic_page_folds_deep_dives_under_their_core_note(self):
        for language in ("zh", "en"):
            with self.subTest(language=language):
                page = build.BY_SRC["topics/post-training.md"][language]
                index = build.topic_index_html(page)
                core = prep_progress.identifier("05-post-training/after-ppo.md")
                self.assertIn(f'data-deep-toggle="{core}"', index)
                self.assertEqual(index.count(f'data-deep-of="{core}"'), len(topics.deep_of("05-post-training/after-ppo.md")))
                self.assertIn("data-deep-all", index)
                rows = re.findall(r'data-progress-id="([^"]+)" data-order', index)
                self.assertEqual(rows[rows.index(core) + 1], prep_progress.identifier("05-post-training/rloo.md"))

    def test_sidebar_lists_deep_dives_under_their_core_note(self):
        page = build.BY_SRC["05-post-training/rloo.md"]["zh"]
        side = build.sidebar_html(page, self.sections, build.NAV.get("group", []))
        folded = re.search(r'<details class="lib-deep"[^>]* open>.*?</details>', side, re.S).group()
        self.assertIn('data-note="05-post-training/rloo.md"', folded)
        self.assertNotIn('data-note="05-post-training/after-ppo.md"', folded)

    def test_page_turns_distinguish_the_core_route_and_optional_reading(self):
        for language in ("en", "zh"):
            for topic in self.tree:
                notes = build.topic_notes(topic, language)
                cores = [note for note in notes if not topics.parent_of(build.note_source(note))]
                for index, note in enumerate(notes):
                    parent = topics.parent_of(build.note_source(note))
                    route = notes if parent else cores
                    position = index if parent else cores.index(note)
                    # the topic's own turns; a note in a study plan also carries the plan's (study_plans.turn_html)
                    footer = re.sub(r'<nav class="page-turn plan-turn".*?</nav>', '', build.page_nav_html(note))
                    for direction, offset in (("prev", -1), ("next", 1)):
                        with self.subTest(note=note.url, direction=direction):
                            turn = re.search(fr'class="page-turn-{direction}" href="([^"]+)"><small>([^<]+)', footer)
                            if not 0 <= position + offset < len(route):
                                self.assertIsNone(turn)
                                continue
                            target = route[position + offset]
                            self.assertEqual(turn[1], note.rel(target.url))
                            deep = topics.parent_of(build.note_source(target))
                            label = ("深读" if deep else "核心笔记") if language == "zh" else ("deep dive" if deep else "core note")
                            self.assertIn(label, turn[2])

    def test_core_note_ends_with_its_deep_dives_and_a_deep_dive_names_its_core(self):
        end = build.page_nav_html(build.BY_SRC["05-post-training/after-ppo.md"]["zh"])
        self.assertIn('class="note-deep"', end)
        self.assertIn("RLOO", end)
        self.assertNotIn('class="note-deep"', build.page_nav_html(build.BY_SRC["05-post-training/rloo.md"]["zh"]))
        head = build.page_header_html(build.BY_SRC["05-post-training/rloo.md"]["en"])
        self.assertIn('class="crumb-deep"', head)
        self.assertIn('href="../05-post-training/after-ppo.html"', head)


if __name__ == "__main__":
    unittest.main()
