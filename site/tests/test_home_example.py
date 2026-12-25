import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build


class FirstCalculationTests(unittest.TestCase):
    """The home page's first calculation is the worked example of Starting out, step for step."""

    @classmethod
    def setUpClass(cls):
        cls.pages, _ = build.discover(build.load_nav())
        cls.known = {page.url for page in cls.pages}
        cls.example = build.home_data()["example"]
        cls.numbers = build.example_numbers(cls.example)
        cls.home = {language: build.BY_SRC["README.md"][language] for language in ("en", "zh")}

    def test_the_numbers_are_the_lessons_numbers(self):
        n = self.numbers
        self.assertEqual(n["predictions"], [1, 2])
        self.assertEqual(n["errors"], [1, 4])
        self.assertEqual(n["loss"], 2.5)
        self.assertEqual(n["terms"], [-2, -8])
        self.assertEqual(n["gradient"], -5)
        self.assertEqual([(s["rate"], s["weight"], s["loss"]) for s in n["steps"]], [(0.1, 1.5, 0.625), (1, 6, 40)])
        for source in ("learn/start-small.md", "learn/start-small.en.md"):
            with self.subTest(source=source):
                lesson = (build.ROOT / source).read_text(encoding="utf-8")
                for text in ("`[1,2]`", "`[2,4]`", "`weight = 1`", "(1+4)/2 = 2.5", "−2", "−8", "−5",
                             "1 − 0.1 × (−5) = 1.5", "(0.25+1)/2 = 0.625", "`weight=6`", "40"):
                    self.assertIn(text, lesson)

    def test_the_lesson_anchors_exist_in_both_languages(self):
        for key in ("lesson", "update"):
            source, anchor = self.example[key].split("#")
            for path in (source, source.replace(".md", ".en.md")):
                with self.subTest(path=path, anchor=anchor):
                    self.assertRegex((build.ROOT / path).read_text(encoding="utf-8"), r"\{#" + anchor + r"\}")

    def test_the_card_draws_both_steps_and_works_without_javascript(self):
        for language, page in self.home.items():
            with self.subTest(language=language):
                build.build_page(page, [], build.NAV["site"]["repo"], self.known)
                card = re.search(r'<figure class="home-hook".*?</figure>', page.body, re.S).group()
                self.assertIn('id="first-calculation"', card)            # the lesson's "change the learning rate" link lands here
                self.assertEqual(card.count('type="radio"'), 2)
                self.assertEqual(card.count(' checked'), 1)
                self.assertRegex(card, r'value="1" data-pick="1" checked')    # the step that goes uphill shows first
                # each step is coloured by its outcome, and each answer is a verdict, then why, its numbers in bold
                self.assertEqual(re.findall(r'<g class="is-(good|bad)" data-step="\d"', card), ["good", "bad"])
                self.assertEqual(re.findall(r'<p class="hook-answer is-(good|bad)" data-step="\d"', card), ["good", "bad"])
                self.assertEqual(re.findall(r'marker-end="url\(#home-hook-(good|bad)\)"', card), ["good", "bad"])
                words = self.example
                self.assertEqual(re.findall(r'<span class="hook-verdict">([^<]+)<span class="hook-colon">', card),
                                 [words["yes_" + language], words["no_" + language]])
                self.assertIn("<b>0.625</b>", card)
                self.assertIn("<b>40</b>", card)
                self.assertIn('aria-live="polite"', card)
                self.assertNotIn("<script", card)
                for value in ("0.625", "40", "1.5", "2.5"):          # both results, computed from [example]
                    self.assertIn(value, card)
                lesson = build.BY_SRC["learn/start-small.md"][language].url
                self.assertIn(f'href="{lesson}#update"', card)

    def test_the_card_picks_a_rate_with_css_only(self):
        styles = (build.SITE / "static/home-shelf.css").read_text(encoding="utf-8")
        for index in range(len(self.example["rates"])):
            self.assertIn(f'.home-hook:has([data-pick="{index}"]:checked) [data-step="{index}"]', styles)
        self.assertIn("@supports not selector(:has(*))", styles)     # without :has() the first-picked step stays
        template = (build.SITE / "template.html").read_text(encoding="utf-8")
        self.assertNotIn("home-example.js", template)
        self.assertFalse((build.SITE / "static/home-example.js").exists())

    def test_the_card_sits_beside_the_title_above_the_three_ways(self):
        for language, page in self.home.items():
            with self.subTest(language=language):
                home = build.home_html(page)
                self.assertLess(home.index('id="home-title"'), home.index('class="home-hook"'))
                self.assertLess(home.index('class="home-hook"'), home.index('id="home-ways-title"'))
                self.assertEqual(home.count('id="first-calculation"'), 1)

    def test_the_card_keeps_its_answer_colours_apart_from_the_group_colours(self):
        styles = (build.SITE / "static/home-shelf.css").read_text(encoding="utf-8")
        for name in ("--hook-good", "--hook-bad", "--g-models", "--g-systems", "--g-applications"):
            self.assertEqual(len(re.findall(rf"{name}:#[0-9A-Fa-f]{{6}}", styles)), 2, name)    # light and dark
        # the answer box never sets display: the radio buttons decide which answer shows
        block = re.search(r"\.hook-answers \.hook-answer \{[^}]*\}", styles).group()
        self.assertNotIn("display", block)


class TypeScaleTests(unittest.TestCase):
    """The home page and the notes share one type scale, the GOV.UK points on a 5px grid."""

    def test_the_scale_has_the_govuk_points(self):
        styles = (build.SITE / "static/style.css").read_text(encoding="utf-8")
        for size, line in (("48", "3.125rem"), ("36", "2.5rem"), ("24", "1.875rem"), ("19", "1.5625rem"), ("16", "1.25rem")):
            with self.subTest(point=size):
                self.assertRegex(styles, rf"--fs-{size}: [\d.]+rem;\s+--lh-{size}: {re.escape(line)};")
        for value in re.findall(r"--lh-\d+: ([\d.]+)rem", styles):   # every line height lands on the 5px grid
            self.assertEqual(float(value) * 16 % 5, 0, value)

    def test_notes_and_home_draw_on_the_same_scale(self):
        reading = (build.SITE / "static/reading.css").read_text(encoding="utf-8")
        for token in ("--fs-48", "--fs-24", "--fs-19", "--fs-16"):
            self.assertIn(f"var({token})", reading)
        styles = (build.SITE / "static/style.css").read_text(encoding="utf-8")
        home = styles[styles.index("/* below the cover: a reading room"):styles.index("/* the finish: one radius")]
        self.assertIn("font-size: var(--fs-36)", home)
        self.assertNotRegex(home, r"font-size: 1\.\d+rem")   # section and card sizes come from the scale


if __name__ == "__main__":
    unittest.main()
