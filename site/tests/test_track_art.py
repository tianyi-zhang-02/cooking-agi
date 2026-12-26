"""The cover strip and track cards draw each track as what it teaches (track_art.py). Every track
has its own drawing, drawings take their colours from CSS only (the area hue and the cinnabar), and
the strip keeps one tick per stop for the reader's progress."""
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import track_art


class TrackArtTests(unittest.TestCase):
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

    def test_every_track_has_its_own_drawing_in_css_colours_only(self):
        tracks = [zone for zone in self.nav["zone"] if zone.get("stops")]
        drawings = set()
        for zone in tracks:
            with self.subTest(track=zone["id"]):
                self.assertIn(zone["id"], track_art.DRAW)
                art = track_art.svg(zone["id"], len(zone["stops"]))
                self.assertIn(f'viewBox="0 0 {len(zone["stops"]) * 12} 100"', art)
                self.assertRegex(art, r'class="art-hot(-line)?"')           # one place in the cinnabar
                self.assertNotRegex(art, r"#[0-9a-fA-F]{3,6}\b")            # no raw colours: hue and accent come from CSS
                self.assertIn('aria-hidden="true"', art)
                drawings.add(art)
        self.assertEqual(len(drawings), len(tracks))

    def test_the_cover_strip_keeps_a_tick_per_stop_over_each_drawing(self):
        page = build.BY_SRC["README.md"]["zh"]
        strip = build.stop_strip_html(page)
        self.assertEqual(strip.count('class="strip-art"'), 14)
        self.assertEqual(len(re.findall(r'class="strip-bar[ "]', strip)), 103)   # one stop per bar; the AI Infra route page folded 12-02; Design 04 added 12-26
        self.assertEqual(strip.count("is-here"), 1)
        self.assertIn("--hue: var(--hue-works)", strip)
        self.assertRegex(strip, r"--d: \d+px")

    def test_hues_and_accent_are_tokens_in_both_themes(self):
        style = (build.SITE / "static/style.css").read_text(encoding="utf-8")
        for theme in (":root {", ':root[data-theme="light"] {'):
            block = style[style.index(theme):style.index("}", style.index(theme))]
            for token in ("--hue-works", "--hue-runs", "--hue-uses", "--hue-builds", "--on-ember"):
                with self.subTest(theme=theme, token=token):
                    self.assertIn(token + ":", block)
        room = (build.SITE / "static/reading-room.css").read_text(encoding="utf-8")
        self.assertIn(".art .art-hot { fill: var(--ember); }", room)
        self.assertIn("mask-image: repeating-linear-gradient(90deg", room)


if __name__ == "__main__":
    unittest.main()
