"""Every lab and every card inside a note draws on one set of styles.

The frame, the buttons and the readouts live once in style.css ("labs"); the cards live in
reading.css ("cards inside notes"). Their stylesheets take every colour from the tokens, nothing
casts a shadow or lifts on hover, and no figure moves until the reader presses a button."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "site/static"
LAB_SHEETS = ["tx-lab.css", "algo-lab.css", "deep-rl-lab.css", "judge-lab.css", "encoder-lab.css",
              "bert-story.css", "clip-lab.css", "method-map.css", "curriculum.css", "learning-views.css"]


def css(name):
    return re.sub(r"/\*.*?\*/", "", (STATIC / name).read_text(encoding="utf-8"), flags=re.S)


def section(name, start, end):
    text = (STATIC / name).read_text(encoding="utf-8")
    return re.sub(r"/\*.*?\*/", "", text[text.index(start):text.index(end, text.index(start))], flags=re.S)


def sheets():
    yield from ((name, css(name)) for name in LAB_SHEETS)
    yield "style.css labs", section("style.css", "/* -------- labs", "/* -------- footer")
    yield "reading.css cards", section("reading.css", "/* cards inside notes", "/* ----------------------------------------------------------------")


class LabStyleTests(unittest.TestCase):
    def test_colours_come_from_the_tokens(self):
        for name, text in sheets():
            with self.subTest(sheet=name):
                self.assertEqual(re.findall(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\(", text), [])

    def test_nothing_casts_a_shadow_or_lifts(self):
        for name, text in sheets():
            with self.subTest(sheet=name):
                shadows = [v for v in re.findall(r"(?:box-shadow|text-shadow)\s*:\s*([^;}]+)", text) if v.strip() != "none"]
                self.assertEqual(shadows, [])
                self.assertNotIn("drop-shadow", text)
                lifts = re.findall(r"[^{}]*:hover[^{}]*\{[^}]*transform[^}]*\}", text)
                self.assertEqual(lifts, [])

    def test_one_frame_and_one_button(self):
        labs = section("style.css", "/* -------- labs", "/* -------- footer")
        self.assertRegex(labs, r"\.widget \{[^}]*border: 1px solid var\(--rule\); border-radius: var\(--r-4\); background: none;")
        self.assertRegex(labs, r"\.lab-btn\.is-primary \{[^}]*background: var\(--ink\); color: var\(--paper\)")
        build = (ROOT / "site/build.py").read_text(encoding="utf-8")
        self.assertNotIn("widget-kicker", build)
        for script, needle in [("tx-lab.js", "'tx-btn lab-btn'"), ("tx-lab.js", "'seg-btn lab-btn'"), ("algo-lab.js", "'lab-btn algo-btn '")]:
            self.assertIn(needle, (STATIC / script).read_text(encoding="utf-8"))
        # each lab's own button styles are gone, so the shared one is the only look
        for name in LAB_SHEETS:
            with self.subTest(sheet=name):
                self.assertNotRegex(css(name), r"\.(?:tx-btn|seg-btn|algo-btn)[^{,]*\{[^}]*background")

    def test_no_figure_moves_until_pressed(self):
        tx = (STATIC / "tx-lab.js").read_text(encoding="utf-8")
        self.assertNotIn("playing = !TX.reduced", tx)
        self.assertNotIn("running = true", tx)
        # the only things a figure does on coming into view: resume what the reader started, or nothing
        # (the moe-balance ticker and the maze loop run only while their own flag is on)
        for call in re.findall(r"TX\.whenVisible\(fig\.root,.*", tx):
            with self.subTest(call=call[:80]):
                self.assertRegex(call, r"if \(playing\) ticker\.start\(\)|function \(\) \{ ticker\.start\(\); \}|function \(\) \{ loop\.start\(\); \}")
        self.assertNotIn("ticker.start, ticker.stop", tx)
        self.assertNotIn("setInterval", (STATIC / "algo-lab.js").read_text(encoding="utf-8").split("function start()")[0])

    def test_cards_have_no_box(self):
        cards = section("reading.css", "/* cards inside notes", "/* ----------------------------------------------------------------")
        for card in ("lesson-recipe", "taste-check", "concept-card", "curriculum-card"):
            with self.subTest(card=card):
                for rule in re.findall(r"[^{}]*\." + card + r"[^{}]*\{([^}]*)\}", cards):
                    self.assertNotRegex(rule, r"background:\s*var\(--panel\)|border-radius|border: 1px")
        style = css("style.css")
        for card in ("lesson-recipe", "taste-check", "concept-card", "curriculum-card", "learning-path"):
            with self.subTest(card=card):
                self.assertNotIn("." + card, style)


if __name__ == "__main__":
    unittest.main()
