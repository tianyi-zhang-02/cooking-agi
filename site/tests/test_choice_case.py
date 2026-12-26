"""Design 04's widgets (site/choice_case.py): one fit per failure, both languages, and numbers that add up."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import choice_case

ROOT = Path(__file__).resolve().parents[2]
NOTE = ROOT / "learn/system-design/choose-the-fix.md"
CJK = re.compile(r"[\u4e00-\u9fff]")


def strings(value):
    if isinstance(value, dict) and set(value) == {"zh", "en"}:
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


class ChoiceCaseTests(unittest.TestCase):
    def test_each_failure_has_one_best_fit(self):
        fits = {case["id"]: [fix for fix in choice_case.FIXES if case[fix][0] == "fit"] for case in choice_case.CASES}
        self.assertEqual(fits, {"a": ["rag"], "b": ["tune"], "c": ["rl"]})

    def test_every_string_has_both_languages(self):
        data = (choice_case.CASES, choice_case.FIX_NAMES, choice_case.VERDICTS, choice_case.WORDS, choice_case.MAP,
                choice_case.ROWS, choice_case.TABLE_NAMES)
        pairs = list(strings(data))
        self.assertGreater(len(pairs), 90)
        for pair in pairs:
            self.assertTrue(pair["zh"] and pair["en"], pair)
            self.assertIsNone(CJK.search(pair["en"]), pair["en"])

    def test_the_drawn_groups_match_the_stated_rates(self):
        for case in choice_case.CASES:
            for fix in choice_case.FIXES:
                if len(case[fix]) < 4:
                    continue
                drawing = case[fix][3]
                groups = drawing["groups"]
                self.assertEqual(len(groups), 12)
                self.assertTrue(all(0 <= attempt < 8 for hits in groups for attempt in hits))
                held = sum(1 for hits in groups if hits)
                p = float(drawing["p"])
                expected = 1 - (1 - p) ** 8
                for lang in ("zh", "en"):
                    text = drawing["result"][lang]
                    self.assertIn(str(held), text)
                    self.assertIn(f"{round(expected * 100)}%", text)
                self.assertLessEqual(abs(held / 12 - expected), 1 / 12, drawing["result"]["en"])

    def test_the_note_uses_the_same_numbers(self):
        self.assertAlmostEqual(1 - 0.9 ** 8, 0.57, places=2)
        self.assertEqual(round((1 - 0.98 ** 8) * 100), 15)
        self.assertEqual(3 * 400 * 50_000, 60_000_000)
        for path in (NOTE, NOTE.with_suffix(".en.md")):
            text = path.read_text(encoding="utf-8")
            self.assertIn("0.57", text)
            self.assertIn("15%", text)
            self.assertIn("1,200", text)
            self.assertEqual(text.count("<!-- widget:choice-case -->"), 1)
            self.assertEqual(text.count("<!-- widget:fix-map -->"), 1)

    def test_case_markup(self):
        for lang in ("zh", "en"):
            markup = choice_case.case_html(lang)
            self.assertEqual(markup.count("data-case-pick="), 3)
            self.assertEqual(markup.count("data-fix-pick="), 3)
            self.assertEqual(markup.count('class="choice-verdict"'), 9)
            # one case and no verdict show before the reader picks
            self.assertEqual(len(re.findall(r'data-for="[abc]"(?! hidden)', markup)), 1)
            self.assertEqual(len(re.findall(r'data-for="[abc]-[a-z]+"[^>]*hidden', markup)), 9)
            self.assertIn('href="#where-each-fix-lands"', markup)

    def test_map_markup(self):
        for lang in ("zh", "en"):
            markup = choice_case.map_html(lang)
            self.assertEqual(markup.count("<svg"), 2)
            ids = re.findall(r'id="([^"]+)"', markup)
            self.assertEqual(len(ids), len(set(ids)))
            for target in re.findall(r"url\(#([^)]+)\)", markup):
                self.assertIn(target, ids)
            # a bare <table>, so build.wrap_tables gives it the usual scroll box
            self.assertEqual(markup.count("<table>"), 1)
            self.assertEqual(markup.count("<tr>"), 1 + len(choice_case.ROWS))
            self.assertEqual(markup.count('class="fix-card"'), 3)


if __name__ == "__main__":
    unittest.main()
