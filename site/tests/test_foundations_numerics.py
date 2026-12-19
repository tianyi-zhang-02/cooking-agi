from pathlib import Path
import re
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


class FoundationsNumericsTests(unittest.TestCase):
    def test_mle_guide_exercises_in_both_languages(self):
        for suffix in ('.md', '.en.md'):
            source = ROOT / ('learn/mle-interview' + suffix)
            loss, ranking = re.findall(r'```python\n(.*?)```', source.read_text(), re.S)
            namespace = {}
            with np.errstate(over='raise', divide='raise', invalid='raise', under='ignore'):
                exec(compile(loss, str(source), 'exec'), namespace)
                mean_ce = namespace['mean_ce']
                expected = (1000 + np.log(2)) / 2
                self.assertAlmostEqual(mean_ce([[1500, 500], [0, 0]], [1, 0]), expected)
                self.assertAlmostEqual(mean_ce([[0, 1000]], [1]), 0.0)
            exec(compile(ranking, str(source), 'exec'), namespace)
            rank = namespace['top_posts']
            posts = [(4, .8), (2, .9), (1, .8), (3, .5)]
            self.assertEqual(rank(iter([]), 2), [])
            for limit in (0, 1, 2, 4, 20):
                self.assertEqual(rank(reversed(posts), limit), [2, 1, 4, 3][:limit])

    def test_llm_guide_masks_future_scores_before_normalizing(self):
        for suffix in ('.md', '.en.md'):
            source = ROOT / ('learn/llm-interview' + suffix)
            snippet, = re.findall(r'```python\n(.*?)```', source.read_text(), re.S)
            namespace = {'print': lambda *args: None}
            with np.errstate(over='raise', divide='raise', invalid='raise', under='ignore'):
                exec(compile(snippet, str(source), 'exec'), namespace)
                masked = namespace['masked_weights']
                for future in (-1000, 0, 1000):
                    scores = [0, np.log(3), 0, 0, 0, 0, future, 0, 0]
                    np.testing.assert_allclose(masked(scores, 6), np.array([1, 3, 1, 1, 1, 1, 0, 0, 0]) / 8)
                np.testing.assert_allclose(masked([1000, 1000], 2), [.5, .5])
                with self.assertRaises(ValueError):
                    masked([0, 0], 0)

    def test_serving_guide_counts_key_and_value_heads(self):
        for suffix in ('.md', '.en.md'):
            source = ROOT / ('learn/inference-serving' + suffix)
            snippet, = re.findall(r'```python\n(.*?)```', source.read_text(), re.S)
            outputs = []
            namespace = {'print': outputs.append}
            exec(compile(snippet, str(source), 'exec'), namespace)
            self.assertEqual(outputs, [1, 20, 5])
            self.assertEqual(namespace['kv_bytes'](1), 128 * 1024)
            self.assertEqual(namespace['kv_bytes'](4096), 512 * 1024**2)

    def test_logistic_example_is_stable_in_both_languages(self):
        for suffix in ('.md', '.en.md'):
            source = ROOT / ('00-foundations/from-linear-to-neural' + suffix)
            snippet = re.findall(r'```python\n(.*?)```', source.read_text(), re.S)[0]
            namespace = {}
            exec(compile(snippet, str(source), 'exec'), namespace)
            with np.errstate(over='raise', divide='raise', invalid='raise', under='ignore'):
                actual = namespace['sigmoid']([-1000, -1, 0, 1, 1000])
            np.testing.assert_allclose(actual, [0, 1 / (1 + np.e), .5, 1 / (1 + np.exp(-1)), 1])
            self.assertTrue(np.all(np.isfinite(actual)))
            self.assertEqual(float(namespace['sigmoid'](0)), .5)


if __name__ == '__main__':
    unittest.main()
