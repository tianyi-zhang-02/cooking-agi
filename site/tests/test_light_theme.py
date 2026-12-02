from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
STYLE = (ROOT / "site/static/style.css").read_text()
SEARCH = (ROOT / "site/static/search.css").read_text()


def declarations(source, selector):
    values = {}
    for match in re.finditer(r"(?m)^[ \t]*" + re.escape(selector) + r"\s*\{([^{}]*)\}", source):
        for name, value in re.findall(r"([\w-]+)\s*:\s*([^;]+);", match[1]):
            values[name] = value.strip()
    return values


def luminance(color):
    channels = [int(color[offset:offset + 2], 16) / 255 for offset in (1, 3, 5)]
    linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
              for value in channels]
    return sum(value * weight for value, weight in zip(linear, (.2126, .7152, .0722)))


def contrast(foreground, background):
    lower, higher = sorted((luminance(foreground), luminance(background)))
    return (higher + .05) / (lower + .05)


class LightThemeTests(unittest.TestCase):
    def test_reading_colors_have_normal_text_contrast(self):
        tokens = declarations(STYLE, ':root[data-theme="light"]')
        for foreground in ("--ink", "--ink-soft", "--muted", "--faint", "--link", "--ember"):
            for background in ("--paper", "--panel", "--code-bg"):
                with self.subTest(foreground=foreground, background=background):
                    self.assertGreaterEqual(contrast(tokens[foreground], tokens[background]), 4.5)

    def test_light_hero_does_not_keep_the_night_scrim(self):
        self.assertEqual(declarations(STYLE, ':root[data-theme="light"] .hero::before')["display"], "none")
        # the cover's title and readout take the reading tokens, so the light theme needs no overrides
        room = (ROOT / "site/static/reading-room.css").read_text(encoding="utf-8")
        for rule in (".page-home .hero-title {", ".strip-pos {"):
            block = room[room.index(rule):room.index("}", room.index(rule))]
            self.assertIn("var(--ink)", block)
            self.assertNotIn("text-shadow: 0", block)
        self.assertEqual(declarations(STYLE, ':root[data-theme="light"] .sky')["display"], "none")

    def test_hero_text_also_contrasts_with_the_horizon(self):
        tokens = declarations(STYLE, ':root[data-theme="light"]')
        hero = declarations(STYLE, ':root[data-theme="light"] .hero')["background"]
        for color in re.findall(r"#[0-9a-fA-F]{6}", hero):
            for token in ("--ink", "--muted"):
                self.assertGreaterEqual(contrast(tokens[token], color), 4.5)

    def test_dark_theme_is_a_lifted_near_black_with_one_reading_colour(self):
        tokens = declarations(STYLE, ":root")
        self.assertEqual(tokens["--paper"], "#111316")    # round 10: a neutral near-black; the default page is white
        self.assertEqual(tokens["--ink-soft"], "#BEC2CA")
        for theme in (":root", ':root[data-theme="light"]'):
            values = declarations(STYLE, theme)
            ratio = contrast(values["--ink-soft"], values["--paper"])
            self.assertGreaterEqual(ratio, 10)              # the reading text: strong, but not glaring (about 10.5:1)
            self.assertLessEqual(ratio, 13)
        # round 7: the cover title is plain ink on the near-black, no glow or scrim (reading-room.css)
        room = (ROOT / "site/static/reading-room.css").read_text(encoding="utf-8")
        self.assertRegex(room, r"\.page-home \.hero-title \{[^}]*color: var\(--ink\);[^}]*text-shadow: none")

    def test_search_uses_a_separate_light_overlay(self):
        dialog = declarations(SEARCH, ':root[data-theme="light"] .note-search')
        backdrop = declarations(SEARCH, ':root[data-theme="light"] .note-search::backdrop')
        self.assertEqual(dialog["background"], "var(--panel)")
        self.assertIn(".20", backdrop["background"])
        self.assertEqual(declarations(SEARCH, ".note-search")["box-shadow"], "var(--elev-search)")
        self.assertEqual(dialog["box-shadow"], "var(--elev-search)")
        dark = declarations(STYLE, ":root")["--elev-search"]
        light = declarations(STYLE, ':root[data-theme="light"]')["--elev-search"]
        self.assertEqual(dark, "0 12px 40px #0003")
        self.assertEqual(light, "0 16px 56px rgba(37, 42, 45, .14)")

    def test_token_integration_keeps_the_reading_room_layout(self):
        self.assertIn("min(800px", declarations(SEARCH.split('@media (max-width')[0], ".note-search")["width"])
        self.assertEqual(declarations(SEARCH, ".note-search-close")["height"], "2.75rem")
        reader = (ROOT / "site/static/reader-hub.css").read_text()
        drawer = declarations(reader.split('@media')[0], ".reader-hub")
        self.assertIn("min(820px", drawer["width"])
        self.assertEqual(drawer["top"], "88px")
        self.assertNotIn("backdrop-filter", drawer)
        self.assertEqual(declarations(reader, ".reader-hub-close")["height"], "44px")


if __name__ == "__main__":
    unittest.main()
