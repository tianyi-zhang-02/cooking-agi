from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build


class Elements(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.elements = []
        self.feed(markup)

    def handle_starttag(self, tag, attributes):
        self.elements.append((tag, dict(attributes)))


class SidebarTests(unittest.TestCase):
    """The reading-state guard in sidebar.js, checked on a small made-up catalogue."""

    def setUp(self):
        self.old_nav = build.NAV
        self.old_sources = build.BY_SRC
        build.NAV = {
            "category": [{"id": "learn", "zh": "学习笔记", "en": "Study notes", "home": "learn/README.md"}],
            "zone": [
                {"id": "models", "zh": "模型怎么读", "en": "How a model reads",
                 "stops": [{"note": "learn/models/example.md", "zh": "第一站", "en": "First stop"},
                           {"note": "learn/core/example.md", "zh": "第二站", "en": "Second stop"}]},
                {"id": "deeper", "zh": "延伸阅读", "en": "Go deeper"},
            ],
            "group": [
                {"id": "basics", "zh": "基础", "en": "Basics", "category": "learn", "zone": "models"},
                {"id": "extra", "zh": "强化学习", "en": "Deep RL", "category": "learn", "zone": "deeper"},
                {"id": "loose", "zh": "散篇", "en": "Loose notes", "category": "learn"},
            ],
        }
        self.sections = []
        build.BY_SRC = {}
        for directory, group in [("learn/core", "basics"), ("learn/models", "basics"), ("learn/rl", "extra"), ("learn/loose", "loose")]:
            section = {"dir": directory, "group": group, "zh": "01 · " + directory, "en": "01 · " + directory, "pages": []}
            for name in ["README", "example"]:
                pair = {}
                for language in ["zh", "en"]:
                    suffix = ".en" if language == "en" else ""
                    stem = "index" if name == "README" else name
                    pair[language] = SimpleNamespace(
                        src=build.ROOT / directory / f"{name}{suffix}.md",
                        url=f"{directory}/{stem}{suffix}.html",
                        title='A & B <example> "title"', section=section, lang=language, kind="article",
                        rel=lambda value: "../../" + value,
                    )
                section["pages"].append(pair)
                build.BY_SRC[f"{directory}/{name}.md"] = pair
            self.sections.append(section)
        self.page = self.sections[0]["pages"][1]["zh"]    # learn/core/example.md: stop 2

    def tearDown(self):
        build.NAV = self.old_nav
        build.BY_SRC = self.old_sources

    def render(self, page=None):
        return build.sidebar_html(page or self.page, self.sections, build.NAV["group"])

    def notes(self, markup):
        return [attrs["data-note"] for tag, attrs in Elements(markup).elements if "data-note" in attrs]

    @unittest.skipUnless(shutil.which("node"), "Node is required for sidebar state tests")
    def test_reading_state_is_bounded_and_filters_untrusted_values(self):
        script = """
const assert = require('node:assert/strict');
const {cleanReading} = require(process.argv[1]);
const known = new Set(Array.from({length: 110}, (_, index) => 'note-' + index));
assert.deepEqual(cleanReading(null, known), {saved: [], recent: []});
assert.deepEqual(cleanReading({saved: 'bad', recent: {}}, known), {saved: [], recent: []});
assert.deepEqual(cleanReading({saved: ['note-1', 'note-1', 'javascript:alert(1)', {}, null], recent: ['note-2']}, known), {saved: ['note-1'], recent: ['note-2']});
const bounded = cleanReading({saved: [...known], recent: [...known]}, known);
assert.equal(bounded.saved.length, 100);
assert.equal(bounded.recent.length, 8);
"""
        result = subprocess.run([shutil.which("node"), "-e", script,
                                 str(build.ROOT / "site/static/sidebar.js")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)



class TopicSidebarTests(unittest.TestCase):
    """Round 10: the sidebar on the real catalogue. Three views, every note once under its topic, the
    same notes in both languages, and titles escaped."""

    @classmethod
    def setUpClass(cls):
        cls.pages, cls.sections = build.discover(build.load_nav())

    def render(self, source="00-foundations/core/multi-head-attention.md", language="zh"):
        return build.sidebar_html(build.BY_SRC[source][language], self.sections, build.NAV.get("group", []))

    def notes(self, markup):
        return [attrs["data-note"] for tag, attrs in Elements(markup).elements if "data-note" in attrs]

    def test_both_languages_list_the_same_notes_with_the_same_bookmark_ids(self):
        zh, en = self.render(language="zh"), self.render(language="en")
        self.assertEqual(self.notes(zh), self.notes(en))
        ids = lambda markup: [attrs["data-progress-id"] for tag, attrs in Elements(markup).elements if "data-progress-id" in attrs]
        self.assertEqual(ids(zh), ids(en))
        self.assertIn('multi-head-attention.html"', en)
        self.assertIn('multi-head-attention.zh.html"', zh)
        for word in ("Topics", "Recent", "Saved"):
            self.assertIn(word, en)
        self.assertNotIn("最近", en)

    def test_views_start_on_topics_and_ids_are_unique(self):
        elements = Elements(self.render()).elements
        panels = {attrs["data-lib-panel"]: attrs for tag, attrs in elements if "data-lib-panel" in attrs}
        self.assertEqual(set(panels), {"topics", "recent", "saved"})
        self.assertNotIn("hidden", panels["topics"])
        self.assertIn("hidden", panels["recent"])
        self.assertIn("hidden", panels["saved"])
        ids = [attrs["id"] for tag, attrs in elements if "id" in attrs]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any(tag == "details" for tag, attrs in elements))

    def test_titles_are_escaped(self):
        page = build.BY_SRC["00-foundations/core/bert.md"]["zh"]
        old = page.title
        try:
            page.title = 'A & B <example> "title"'
            markup = self.render()
        finally:
            page.title = old
        self.assertIn("&lt;example&gt;", markup)
        self.assertNotIn("<example>", markup)


if __name__ == "__main__":
    unittest.main()
