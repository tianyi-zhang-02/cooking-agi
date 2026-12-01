"""Round 6, one map: the drawer, the line above each title and search results all follow the
tracks in nav.toml; each thing has one name; the Star request and the coverage table live in the
footer."""
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "site/static"


class OneMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patches = [patch.dict(build.NAV), patch.dict(build.BY_SRC)]
        for item in cls.patches:
            item.start()
        cls.nav = build.load_nav()
        cls.pages, cls.sections = build.discover(cls.nav)

    @classmethod
    def tearDownClass(cls):
        for item in cls.patches:
            item.stop()

    def drawer(self, source, language="zh"):
        page = build.BY_SRC[source][language]
        return build.sidebar_html(page, self.sections, self.nav["group"])

    def test_the_drawer_lists_each_track_in_order_and_every_note_once(self):
        markup = self.drawer("00-foundations/deep-dives/training-step.md")
        notes = re.findall(r'data-note="([^"]+)"', markup)
        self.assertEqual(len(notes), len(set(notes)))
        tracks = re.findall(r'data-track="([^"]+)"', markup)
        self.assertEqual([zone["id"] for zone in self.nav["zone"]], tracks)
        for zone in self.nav["zone"]:
            block = markup[markup.index(f'data-track="{zone["id"]}"'):]
            stops = re.findall(r'class="drawer-stops">(.*?)</ol>', block)
            listed = re.findall(r'data-note="([^"]+)"', stops[0]) if zone.get("stops") else []
            self.assertEqual(listed, [stop["note"] for stop in zone.get("stops", [])])
        # every note that belongs to a Foundations group is in the drawer, except the authors' coverage table
        expected = {build.note_source(pair["zh"]) for section in self.sections
                    for pair in section["pages"]
                    if {g["id"]: g for g in self.nav["group"]}.get(section["group"], {}).get("category")}
        self.assertEqual(expected - set(notes), {"learn/coverage.md"})

    def test_the_line_above_the_title_names_the_place_on_the_map(self):
        cases = {
            "00-foundations/deep-dives/training-step.md": ("模型怎么学", "第 2 站，共 8 站"),
            "00-foundations/deep-dives/muon.md": ("模型怎么学", "更多笔记"),
            "05-post-training/deep-rl/dqn.md": ("延伸阅读", "强化学习"),
            "learn/self-check.md": ("开始", ""),
            "my-reading.md": ("开始", ""),
        }
        for source, (area, place) in cases.items():
            with self.subTest(source=source):
                self.assertEqual(build.map_place(build.BY_SRC[source]["zh"])[::2], (area, place))
        english = build.map_place(build.BY_SRC["00-foundations/deep-dives/training-step.md"]["en"])
        self.assertEqual(english[::2], ("How a model learns", "Stop 2 of 8"))

    def test_search_results_say_where_a_note_sits_not_its_folder(self):
        kv_page = build.BY_SRC["00-foundations/deep-dives/kv-cache-and-inference.md"]["zh"]
        kv_page.search_sections = []          # filled by build_page in a real build
        kv = build.json.loads(build.search_index([kv_page], "zh")[0])[0]
        self.assertEqual(kv["s"], "模型怎么跑起来 · 第 2 站，共 7 站")
        script = (STATIC / "search.js").read_text(encoding="utf-8")
        self.assertNotIn("note-search-path", script)

    def test_one_name_for_the_chronicle_and_for_start(self):
        for language, name in (("zh", "编年史"), ("en", "Tech history")):
            self.assertEqual(build.BY_SRC["learn/technology-timeline.md"][language].title, name)
        for source in ("learn/technology-timeline.md", "learn/rl-timeline.md", "learn/technology-timeline.en.md",
                       "learn/rl-timeline.en.md", "site/nav.toml"):
            text = (ROOT / source).read_text(encoding="utf-8")
            for old in ("技术世界树", "技术树", "Technology tree", "technology tree", "world tree"):
                self.assertNotIn(old, text, source)
        for source in ("learn/self-check.md", "my-reading.md"):
            head = build.page_header_html(build.BY_SRC[source]["zh"])
            for old in ("学习导航", "阅读导航", "阅读工具"):
                self.assertNotIn(old, head)

    def test_the_footer_holds_the_coverage_table_and_the_star_link(self):
        home = build.home_data()
        self.assertIn("learn/coverage.md", [link.get("href") for link in home["foot"]["links"]])
        self.assertIn('class="star-link"', build.star_link("owner/repo", True))
        hub = (STATIC / "reader-hub.js").read_text(encoding="utf-8")
        self.assertNotIn("star-toast", hub)                       # no pop-up any more
        self.assertNotIn("star-toast", (STATIC / "reader-hub.css").read_text(encoding="utf-8"))
        buddy = (STATIC / "study-buddy.js").read_text(encoding="utf-8")
        self.assertIn("setOpen(stored.open === true, false)", buddy)   # folded until the reader opens it
        self.assertNotIn("sb-bubble", buddy)


if __name__ == "__main__":
    unittest.main()
