"""The starter route (learn/start-small, the home page's "From one small model"): its worked
example still runs and gives the numbers the text and the home page use, and its time blocks add up."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import build
import paritycheck

PAGE = ROOT / "learn/start-small"


class StartSmallTests(unittest.TestCase):
    def test_six_practice_steps_preserve_deep_links(self):
        anchors = ["starting-point", "first-two", "prediction", "next-four", "update", "next-six"]
        for suffix in ("", ".en"):
            source = Path(f"{PAGE}{suffix}.md").read_text()
            self.assertEqual(re.findall(r"^## .*?\{#([^}]+)\}", source, re.M), anchors)
            lesson, extra = source.split("{#keep-going}")
            self.assertEqual(lesson.count("<summary>"), 6)
            self.assertNotIn("```python", lesson)
            self.assertEqual(extra.count("```python"), 2)
            key = build.prep_progress.identifier("learn/start-small.md")
            self.assertIn(f"self-check{suffix}.md#practice-{key}", lesson)
            self.assertIn("#first-calculation", lesson)

    def test_bilingual_structure_anchors_and_code_match(self):
        chinese, english = [Path(f"{PAGE}{suffix}.md").read_text() for suffix in ("", ".en")]
        self.assertEqual(paritycheck.shape(chinese), paritycheck.shape(english))
        self.assertEqual(re.findall(r"\{#([^}]+)\}", chinese), re.findall(r"\{#([^}]+)\}", english))
        self.assertEqual(re.findall(r"```python\n(.*?)```", chinese, re.S),
                         re.findall(r"```python\n(.*?)```", english, re.S))
        for source in (chinese, english):
            self.assertFalse(paritycheck.source_issues(source))
            body, _ = build.render_markdown(source)
            self.assertNotIn('markdown="1"', body)
            for anchor in re.findall(r"\{#([^}]+)\}", source):
                self.assertIn(f'id="{anchor}"', body)

    def test_beginner_examples_execute_and_match_the_numbers(self):
        source = Path(f"{PAGE}.md").read_text()
        blocks = re.findall(r"```python\n(.*?)```", source, re.S)
        self.assertEqual(len(blocks), 2)
        namespace = {}
        captured = StringIO()
        with redirect_stdout(captured):
            for block in blocks:
                exec(compile(block, "start-small.md", "exec"), namespace)
        self.assertEqual(captured.getvalue().splitlines(), ["2.5", "1.5 0.625"])
        self.assertEqual(namespace["gradient"], -5.0)
        self.assertEqual(namespace["weight"], 1.5)
        predict = namespace["predict"]
        mse = namespace["mean_squared_error"]
        self.assertAlmostEqual(mse(predict([1, 2], 1.01), [2, 4]), 2.45025)
        self.assertEqual(mse(predict([1, 2], 2.5), [2, 4]), 0.625)
        self.assertEqual(mse(predict([1, 2], 2), [2, 4]), 0)
        self.assertEqual(predict([3], 1.5), [4.5])
        self.assertLess(mse(predict([3], 1.5), [5]), mse(predict([3], 2), [5]))
        offset = 1e-5
        upper = namespace["mean_squared_error"](namespace["predict"]([1.0, 2.0], 1.0 + offset), [2.0, 4.0])
        lower = namespace["mean_squared_error"](namespace["predict"]([1.0, 2.0], 1.0 - offset), [2.0, 4.0])
        self.assertAlmostEqual((upper - lower) / (2 * offset), namespace["gradient"])
        self.assertEqual(namespace["mean_squared_error"](namespace["predict"]([1.0, 2.0], 6.0), [2.0, 4.0]), 40.0)
        for predictions, targets in (([], []), ([1], [1, 2])):
            with self.assertRaises(ValueError):
                namespace["mean_squared_error"](predictions, targets)

    def test_small_example_table_keeps_semantics_in_both_languages(self):
        for suffix in ("", ".en"):
            body, _ = build.render_markdown(Path(f"{PAGE}{suffix}.md").read_text())
            compact = re.search(r'<div class="compact-table">(.*?)</table>', body, re.S)
            self.assertIsNotNone(compact)
            self.assertEqual(compact.group(1).count('<th>'), 4)
            self.assertEqual(re.findall(r'<td>(\d+)</td>', compact.group(1)),
                             ['1', '2', '1', '1', '2', '4', '2', '4'])

    def test_suggested_time_blocks_add_up_in_both_languages(self):
        for suffix in ("", ".en"):
            source = Path(f"{PAGE}{suffix}.md").read_text()
            totals = []
            for table in re.findall(r"(?:^\|[^\n]+\n)+", source, re.M):
                minutes = re.findall(r"^\| (\d+) (?:分钟|minutes) \|", table, re.M)
                if minutes:
                    totals.append(sum(map(int, minutes)))
            self.assertEqual(totals, [90, 180, 300], suffix)

    def test_no_interview_route_is_left(self):
        for suffix in ("", ".en"):
            source = Path(f"{PAGE}{suffix}.md").read_text()
            self.assertNotRegex(source, r"面试|[Ii]nterview|LeetCode|speedrun\.")


if __name__ == "__main__":
    unittest.main()
