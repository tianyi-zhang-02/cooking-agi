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
    """The drawer is one map: Start, then each track's stops in order, then the track's other notes
    folded under "More notes"; areas without stops list their groups; nothing drops out."""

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

    def test_stops_come_first_in_track_order_then_the_other_notes(self):
        markup = self.render()
        self.assertEqual(self.notes(markup)[:2], ["learn/models/example.md", "learn/core/example.md"])
        self.assertIn('<span class="stop-n">01</span><span class="drawer-name">第一站</span>', markup)
        more = markup[markup.index('data-grp="more-models"'):]
        self.assertIn("更多笔记", more)
        self.assertLess(more.index("learn/core/README.md"), more.index("learn/models/README.md"))
        self.assertIn('<span class="drawer-sub">learn/core</span>', more)   # the old group, without "01 ·"

    def test_every_note_is_listed_once_including_those_on_no_track(self):
        notes = self.notes(self.render())
        self.assertEqual(len(notes), len(set(notes)))
        self.assertEqual(set(notes), set(build.BY_SRC))
        self.assertIn('data-track="other"', self.render())

    def test_the_current_stop_shows_its_position_and_only_its_own_fold_opens(self):
        elements = Elements(self.render()).elements
        self.assertIn("2 / 2", self.render())
        self.assertFalse(any(tag == "details" and "open" in attrs for tag, attrs in elements))
        active = [attrs for tag, attrs in elements if tag == "a" and attrs.get("class") == "active"]
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["aria-current"], "page")
        readme = self.sections[0]["pages"][0]["zh"]   # not a stop: its "More notes" opens
        opened = [attrs["data-grp"] for tag, attrs in Elements(self.render(readme)).elements if tag == "details" and "open" in attrs]
        self.assertEqual(opened, ["more-models"])
        self.assertIn("2 站", self.render(readme))

    def test_an_area_without_stops_lists_its_groups(self):
        markup = self.render()
        area = markup[markup.index('data-track="deeper"'):markup.index('data-track="other"')]
        self.assertIn("延伸阅读", area)
        self.assertIn('data-grp="extra"', area)
        self.assertIn("<summary>强化学习", area)

    def test_bilingual_links_share_bookmark_identity(self):
        versions = [self.notes(self.render(self.sections[0]["pages"][1][language])) for language in ["zh", "en"]]
        self.assertEqual(versions[0], versions[1])
        markup = self.render(self.sections[0]["pages"][1]["en"])
        self.assertIn("example.en.html", markup)
        self.assertIn("Find this note", markup)
        self.assertIn("More notes", markup)
        self.assertNotIn("定位本篇", markup)

    def test_titles_escaped(self):
        markup = self.render()
        self.assertIn("&lt;example&gt;", markup)
        self.assertNotIn("<example>", markup)

    def test_controls_have_no_javascript_fallback(self):
        elements = Elements(self.render()).elements
        controls = next(attrs for tag, attrs in elements if attrs.get("class") == "side-directory-actions")
        self.assertIn("hidden", controls)
        self.assertTrue(any(tag == "details" for tag, attrs in elements))
        ids = [attrs["id"] for tag, attrs in elements if "id" in attrs]
        self.assertEqual(len(ids), len(set(ids)))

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


if __name__ == "__main__":
    unittest.main()
