"""The starter route (learn/start-small, the home page's "From one small model"): its worked
example still runs and gives the numbers the text and the home page use, and its time blocks add up."""
from contextlib import redirect_stdout
from io import StringIO
from math import log
from pathlib import Path
import re
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import build
import paritycheck
import topics

PAGE = ROOT / "learn/start-small"


class StartSmallTests(unittest.TestCase):
    def test_follow_up_exercises_link_in_order_in_both_languages(self):
        route = ["learn/start-small.md", *topics.DATA["start"], "learn/start-small.md"]
        for suffix in (".md", ".en.md"):
            pages = [ROOT / note.replace(".md", suffix) for note in route]
            for current, following in zip(pages, pages[1:]):
                with self.subTest(note=current.name):
                    source = current.read_text()
                    if current != pages[0]:
                        self.assertRegex(source, r"(?m)^## .+ \{#coffee-order\}$")
                        self.assertEqual(source.count("<!-- widget:coffee-receipt -->"), 1)
                    else:
                        self.assertIn("from-linear-to-neural" + suffix + "#coffee-receipt", source)
                    targets = re.findall(r"\]\(([^)#]+\.md)(?:#[^)]*)?\)", source)
                    self.assertIn(following, [(current.parent / path).resolve() for path in targets])

    def test_coffee_receipts_and_completion_loss(self):
        first, _, _, training, _ = topics.DATA["start"]
        for suffix in (".md", ".en.md"):
            lesson = (ROOT / first.replace(".md", suffix)).read_text()
            rows = re.findall(r"^\| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", lesson, re.M)
            self.assertEqual(len(rows), 3)
            for count, initial, adjustment, wait in rows:
                extra = max(0, int(count) - 2)
                self.assertEqual(int(initial), 2 * int(count))
                self.assertEqual(int(adjustment), extra)
                self.assertEqual(int(wait), int(initial) - extra)
            self.assertEqual([int(row[-1]) for row in rows], [2, 4, 5])
            scoring = (ROOT / training.replace(".md", suffix)).read_text()
            probabilities = re.findall(r"^\| [^|]+ \| [^|]+ \| (0\.\d+) \|$", scoring, re.M)
            self.assertEqual(len(probabilities), 2)
            loss = -sum(log(float(prob)) for prob in probabilities) / len(probabilities)
            self.assertIn(f"**{loss:.3f}**", scoring)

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
