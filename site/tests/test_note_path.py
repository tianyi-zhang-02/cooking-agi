import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build
import note_path

ROOT = Path(__file__).resolve().parents[2]
NOTES = ["00-foundations/core/multi-head-attention.md", "00-foundations/core/tokenization.md",
         "00-foundations/core/residual-connections.md"]


def english(source):
    return source[:-3] + ".en.md"


def shape(body, markdown="", lang="en"):
    return note_path.shape(body, lang, markdown, lambda text: max(1, len(text) // 100), build.search_prose)


SAMPLE_MD = """## One {#one}

<!-- path:step -->

x

## Two {#two}

<!-- path:step -->

y

## Side {#side}

<!-- path:optional -->

z

## Self-check {#self-check}
"""
SAMPLE = """<p>Intro.</p>
<h2 id="one">One</h2>
<!-- path:step -->
<!-- path:result -->
<p>Head A gets <code>2.5</code>.</p>
<!-- path:turn -->
<p><strong>Will head B land closer to 2 or to 4?</strong></p>
<details>
<summary>Check both heads</summary>
<p>3.5, closer to 4.</p>
</details>
<h2 id="two">Two</h2>
<!-- path:step -->
<h3 id="a">1. First</h3>
<p>a</p>
<h3 id="b">2. Second</h3>
<p>b</p>
<h3 id="c">Aside</h3>
<p>c</p>
<p><span id="old"></span></p>
<a id="interview"></a><h2 id="side">Side</h2>
<!-- path:optional -->
<p>z</p>
<h2 id="self-check">Self-check</h2>
<p>end</p>
"""


class MarkerTests(unittest.TestCase):
    """The markers authors write (note_path.py): what each one draws, and the mistakes the build stops on."""

    def test_steps_optional_sections_and_boxes(self):
        body, path = shape(SAMPLE, SAMPLE_MD)
        self.assertEqual([step["id"] for step in path["steps"]], ["one", "two"])
        self.assertEqual(path["optional"], ["side"])
        self.assertEqual(path["rest"], ["side"])
        self.assertTrue(path["fork"])
        self.assertNotIn("<!-- path:", body)
        self.assertEqual(len(re.findall(r'<div class="path-badge" data-path-step="\d"', body)), 2)
        self.assertIn('<span class="path-badge-step">Step 2 / 2</span>', body)
        self.assertIn('<div class="path-result"><span class="path-label">Result</span><p>Head A gets <code>2.5</code>.</p></div>', body)
        turn = re.search(r'<div class="path-turn">.*?</details></div>', body, re.S).group(0)
        self.assertIn('<p class="path-question">Will head B land closer to 2 or to 4?</p>', turn)
        self.assertIn('<summary>Check both heads<span class="path-chev"', turn)     # the author's own label
        self.assertIn("<p>3.5, closer to 4.</p>", turn)

    def test_numbered_headings_become_a_stepper_that_ends_at_an_unnumbered_one(self):
        body, _ = shape(SAMPLE, SAMPLE_MD)
        steps = re.search(r'<ol class="path-steps">(.*?)</ol>', body, re.S).group(1)
        self.assertEqual(re.findall(r'<h3 id="([^"]+)"', steps), ["a", "b"])
        self.assertIn('<span class="path-s-number">1. </span>First</h3>', steps)
        self.assertIn('</ol><h3 id="c">Aside</h3>', body)

    def test_an_optional_section_folds_with_its_heading_and_anchors_in_view(self):
        body, _ = shape(SAMPLE, SAMPLE_MD)
        fold = re.search(r'<div class="path-fork" id="path-optional">.*?<details class="path-opt" data-path-opt="side">'
                         r'<summary>(.*?)</summary><div class="path-opt-body path-body">(.*?)</div></details>', body, re.S)
        self.assertIsNotNone(fold)
        self.assertIn('<a id="interview"></a>', fold.group(1))
        self.assertIn('<span id="old"></span>', fold.group(1))     # an old anchor above the heading opens with it
        self.assertIn('<h2 id="side">Side</h2>', fold.group(1))
        self.assertIn("Optional · 1 min", fold.group(1))
        self.assertIn("<p>z</p>", fold.group(2))
        self.assertIn('<h2 id="self-check">Self-check</h2>\n<p>end</p>', body)

    def test_a_note_without_markers_is_left_alone(self):
        self.assertEqual(shape("<h2 id='a'>A</h2><p>x</p>"), ("<h2 id='a'>A</h2><p>x</p>", None))

    def test_misplaced_markers_stop_the_build(self):
        cases = {
            "unknown": SAMPLE.replace("path:result", "path:resultt"),
            "result before a list": SAMPLE.replace("<p>Head A gets <code>2.5</code>.</p>", "<ul><li>2.5</li></ul>"),
            "step off a heading": SAMPLE.replace("<p>c</p>", "<!-- path:step -->\n<p>c</p>"),
            "one step": SAMPLE.replace('<h2 id="two">Two</h2>\n<!-- path:step -->', '<h2 id="two">Two</h2>'),
            "no explicit id": SAMPLE.replace('<h2 id="two">', '<h2 id="two-x">'),
        }
        for name, body in cases.items():
            with self.subTest(name), self.assertRaises(note_path.PathError):
                shape(body, SAMPLE_MD)


class PathNoteTests(unittest.TestCase):
    """The notes that carry a path: both languages mark the same sections, and the page draws it."""

    @classmethod
    def setUpClass(cls):
        cls.old_nav, cls.old_sources = dict(build.NAV), dict(build.BY_SRC)
        cls.nav = build.load_nav()
        cls.pages, cls.sections = build.discover(cls.nav)
        cls.known = {page.url for page in cls.pages}

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_sources)

    def test_every_note_with_markers_marks_the_same_sections_in_both_languages(self):
        marked = sorted(str(path.relative_to(ROOT)) for path in ROOT.rglob("*.md")
                        if ".git" not in path.parts and "_site" not in path.parts and not path.name.endswith(".en.md")
                        and re.search(r"(?m)^<!--\s*path:", path.read_text(encoding="utf-8")))
        self.assertLessEqual(set(NOTES), set(marked))
        for source in marked:
            with self.subTest(source=source):
                zh = (ROOT / source).read_text(encoding="utf-8")
                en = (ROOT / english(source)).read_text(encoding="utf-8")
                self.assertEqual(note_path.markers(zh), note_path.markers(en))

    def test_the_page_draws_the_path_in_its_head_body_and_rail(self):
        template = (ROOT / "site/template.html").read_text(encoding="utf-8")
        for source in NOTES:
            for lang in ("zh", "en"):
                with self.subTest(source=source, lang=lang):
                    page = build.BY_SRC[source][lang]
                    build.build_page(page, [], self.nav["site"]["repo"], self.known)
                    output = build.assemble(page, self.sections, self.nav, "test", template)
                    steps = page.path["steps"]
                    self.assertGreaterEqual(len(steps), 2)
                    self.assertNotIn("<!-- path:", output)
                    self.assertIn("page-path", re.search(r'<body class="([^"]+)"', output).group(1))
                    road = re.search(r'<nav class="path-road".*?</nav>', output, re.S).group(0)
                    self.assertEqual(re.findall(r'<li data-path-stop="\d+"><a href="#([^"]+)"', road), [s["id"] for s in steps])
                    self.assertEqual(len(re.findall(r'class="path-badge"', page.body)), len(steps))
                    self.assertEqual(len(re.findall(r'<details class="path-opt"', page.body)), len(page.path["optional"]))
                    rail = re.search(r'<nav class="toc"[^>]*>(.*?)</nav>', output, re.S).group(1)
                    self.assertEqual(re.findall(r'<li class="toc-step" data-path-stop="\d+"><a href="#([^"]+)"', rail),
                                     [s["id"] for s in steps])
                    self.assertIn("static/note-path.js", output)
                    self.assertIn("static/note-path.css", output)
                    # the whole main path is shorter than the note, and each step has its own minutes
                    self.assertLess(page.path["main_minutes"], page.read_minutes)
                    self.assertTrue(all(step["minutes"] >= 1 for step in steps))

    def test_search_reads_the_note_without_the_path_labels(self):
        page = build.BY_SRC[NOTES[0]]["en"]
        build.build_page(page, [], self.nav["site"]["repo"], self.known)
        text = " ".join(section[2] for section in page.search_sections)
        for label in ("Step 1 / 6", "Your turn", "Main path done", "Optional ·"):
            self.assertNotIn(label, text)
        self.assertIn("Will head B land closer to 2 or to 4?", text)

    def test_other_notes_load_none_of_it(self):
        template = (ROOT / "site/template.html").read_text(encoding="utf-8")
        unmarked = next(source for source in sorted(build.BY_SRC) if source.startswith("00-foundations/")
                        and source.endswith(".md") and "en" in build.BY_SRC[source]
                        and not re.search(r"(?m)^<!--\s*path:", (ROOT / source).read_text(encoding="utf-8")))
        page = build.BY_SRC[unmarked]["en"]
        build.build_page(page, [], self.nav["site"]["repo"], self.known)
        output = build.assemble(page, self.sections, self.nav, "test", template)
        self.assertIsNone(page.path)
        self.assertNotIn("note-path", output)
        self.assertNotIn("path-road", output)


if __name__ == "__main__":
    unittest.main()
