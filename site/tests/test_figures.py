"""The figure registry (figures.py): every interactive figure in the notes has one of five kinds, the
build writes it on the figure's root, and both languages carry the same figures."""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import figures

ROOT = Path(__file__).resolve().parents[2]


def sources(suffix):
    for path in sorted(ROOT.rglob(f"*{suffix}")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(("_site/", "site/", ".git/", "node_modules/")):
            continue
        if suffix == ".md" and path.name.endswith(".en.md"):
            continue
        yield path


class FigureRegistryTests(unittest.TestCase):
    def test_every_widget_in_the_notes_is_a_figure_with_a_kind_or_page_furniture(self):
        names = set()
        for path in sources(".md"):
            names.update(re.findall(r"<!-- widget:([a-z0-9-]+)", path.read_text(encoding="utf-8")))
        self.assertGreater(len(names), 80)
        for name in sorted(names):
            with self.subTest(widget=name):
                value = figures.kind(name)
                self.assertTrue(value is None and name in figures.NOT_FIGURES or value in figures.KINDS, name)

    def test_named_exceptions_and_labs_use_the_five_kinds(self):
        for value in list(figures.NAMED.values()) + list(figures.LABS.values()) + [v for _, v in figures.PREFIX]:
            self.assertIn(value, figures.KINDS)

    def test_tagging_adds_one_kind_to_each_root(self):
        body = ('<div data-widget="step-bpe-merges"></div><div data-widget="track-map"></div>'
                '<div class="drl" data-drl-lab="x"></div><div data-learning-views="kv-cache"></div>')
        tagged = figures.tag(body)
        self.assertIn('data-widget="step-bpe-merges" data-figure-kind="stepper"', tagged)
        self.assertNotIn('data-widget="track-map" data-figure-kind', tagged)        # page furniture
        self.assertIn('data-drl-lab="x" data-figure-kind="explorer"', tagged)
        self.assertIn('data-learning-views="kv-cache" data-figure-kind="code"', tagged)
        self.assertEqual(figures.tag(tagged), tagged)                               # tagging twice changes nothing

    def test_a_lab_with_a_value_keeps_its_attribute_whole(self):
        body = '<div data-judge-lab="pairwise"><p>x</p></div><div data-drl-lab="double-q"></div>'
        tagged = figures.tag(body)
        self.assertIn('data-judge-lab="pairwise" data-figure-kind="explorer"', tagged)
        self.assertIn('data-drl-lab="double-q" data-figure-kind="explorer"', tagged)
        self.assertEqual(figures.tag(tagged), tagged)

    def test_the_built_labs_keep_their_names(self):
        """Each lab's script reads its name from the attribute; a kind written inside it leaves the
        reader with the no-JavaScript fallback."""
        site = ROOT / "_site"
        if not site.exists():
            self.skipTest("build the site first")
        broken, labs = [], 0
        for path in site.rglob("*.html"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            labs += len(re.findall(r'data-(?:drl|judge|encoder)-lab="[a-z0-9-]+"', text))
            if re.search(r'data-figure-kind="[a-z]+"="', text):
                broken.append(path.relative_to(site).as_posix())
        self.assertEqual(broken, [])
        self.assertGreaterEqual(labs, 30)

    def test_both_languages_carry_the_same_figures(self):
        site = ROOT / "_site"
        if not site.exists():
            self.skipTest("build the site first")
        counts = {}
        def language_of(path):   # X.html is English, X.zh.html Chinese; old X.en.html addresses are redirects
            if path.name.endswith(".en.html"):
                return None
            return "zh" if path.name.endswith(".zh.html") else "en"

        for language in ("zh", "en"):
            kinds = []
            for path in site.rglob("*.html"):
                if language_of(path) != language:
                    continue
                kinds += re.findall(r'data-figure-kind="([a-z]+)"', path.read_text(encoding="utf-8", errors="ignore"))
            counts[language] = sorted(kinds)
        self.assertGreater(len(counts["zh"]), 100)
        self.assertEqual(counts["zh"], counts["en"])
        self.assertTrue(set(counts["zh"]) <= set(figures.KINDS))


if __name__ == "__main__":
    unittest.main()
