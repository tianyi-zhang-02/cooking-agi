"""Round 8: one hairline grid for the things a reader picks from. A shelf's first note lists the
shelf's other notes as cells; the self-check tools and track index are framed; the chronicle shows
no reading time."""
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build

STATIC = Path(__file__).resolve().parents[1] / "static"


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patches = [patch.dict(build.NAV), patch.dict(build.BY_SRC)]
        for item in cls.patches:
            item.start()
        cls.nav = build.load_nav()
        cls.pages, cls.sections = build.discover(cls.nav)
        for page in cls.pages:
            page.body = page.body or "<p>text</p>"

    @classmethod
    def tearDownClass(cls):
        for item in cls.patches:
            item.stop()

    def test_every_shelf_opens_on_a_grid_of_its_other_notes(self):
        shelf_zones = {"deeper", "moving"}
        homes = [g for g in self.nav["group"] if g.get("zone") in shelf_zones and g.get("home") and g["id"] != "history"]
        self.assertGreaterEqual(len(homes), 9)
        self.assertEqual(len({g["home"] for g in homes}), len(homes))         # each shelf has its own first note
        for group in homes:
            for language in ("zh", "en"):
                with self.subTest(shelf=group["id"], language=language):
                    page = build.BY_SRC[group["home"]][language]
                    index = build.shelf_index_html(page)
                    notes = sum(len(sec["pages"]) for sec in self.sections if sec["group"] == group["id"])
                    self.assertEqual(len(re.findall(r'class="cell-link"', index)), notes - 1)
                    self.assertNotIn(f'href="{page.rel(page.url)}"', index)  # not itself

    def test_a_stop_has_no_shelf_index(self):
        page = build.BY_SRC["00-foundations/deep-dives/training-step.md"]["zh"]
        self.assertEqual(build.shelf_index_html(page), "")

    def test_one_grid_look(self):
        style = (STATIC / "style.css").read_text(encoding="utf-8")
        self.assertIn(".cells { display: grid;", style)
        self.assertIn("border: 1px solid var(--rule); font-family: var(--sans), var(--cjk); }", style)   # the self-check tools
        self.assertIn(".page-technology-tree .article-plate { display: none; }", (STATIC / "chronicle.css").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
