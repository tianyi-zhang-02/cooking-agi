import itertools
import math
from pathlib import Path
import runpy
import unittest


NOTES = Path(__file__).resolve().parents[2] / "05-post-training"
REWARD = runpy.run_path(str(NOTES / "deep-rl/code/reward_learning_checks.py"))


class RLAssumptionTests(unittest.TestCase):
    def check_notes(self, chapter, *terms):
        for suffix in (".md", ".en.md"):
            with self.subTest(chapter=chapter, language=suffix):
                source = (NOTES / (chapter + suffix)).read_text(encoding="utf-8")
                for term in terms:
                    self.assertIn(term, source)

    def test_nine_right_choices_are_possible_under_a_tie(self):
        def likelihood(gap):
            right = 1 / (1 + math.exp(-gap))
            return math.comb(10, 9) * right ** 9 * (1 - right)

        self.assertEqual(likelihood(0), 10 / 1024)
        estimate = math.log(9)
        for alternative in (0, 1, estimate - 0.01, estimate + 0.01):
            self.assertGreater(likelihood(estimate), likelihood(alternative))
        self.check_notes("deep-rl/imitation-and-rewards", "10/1024", r"\hat p=9/10", r"\ln9")

    def test_rankings_cannot_identify_a_shared_intercept(self):
        scores = [math.log(4), math.log(2), 0]
        shifted = [score + 10 for score in scores]
        for size in (2, 3):
            for order in itertools.permutations(range(size)):
                ranking = REWARD["ranking_statistics"](scores[:size], order)
                translated = REWARD["ranking_statistics"](shifted[:size], order)
                self.assertAlmostEqual(ranking["loss"], translated["loss"])
                if size == 2:
                    self.assertAlmostEqual(ranking["loss"], REWARD["pair_loss"](*(scores[idx] for idx in order)))
        self.check_notes("reward-ranking", "Fisher", "Hessian", "$K=2$")

    def test_uniform_position_estimates_a_mean_not_a_sum(self):
        for discount in (1.0, 0.5):
            for actions in itertools.product((0, 1), repeat=2):
                scores = [action - 0.5 for action in actions]
                advantages = [4 * action - 2 for action in actions]
                terms = [discount ** step * score * advantages[step] for step, score in enumerate(scores)]
                self.assertEqual(sum(terms), 1 + discount)
                self.assertEqual(sum(terms) / len(terms), (1 + discount) / 2)
        self.check_notes("rlhf/value-and-advantage", r"\mathbb E_\tau\left[\sum_{t=0}^{T-1}\gamma^t", "$1/T$")

    def test_box_position_and_relabeling(self):
        states = list(itertools.combinations(range(6), 2))
        self.assertEqual(len(states), 15)
        for start_hand, start_box in states:
            for actions in itertools.product((-1, 1), repeat=6):
                hand, box, furthest = start_hand, start_box, start_hand
                for action in actions:
                    hand = max(0, hand + action)
                    if hand == box:
                        box += 1
                    furthest = max(furthest, hand)
                    self.assertEqual(box, max(start_box, furthest + 1))
                    self.assertEqual(box == 6, hand == 5)
                    if box == 6:
                        break

        for positions, expected in (([3, 3, 4, 5, 6], 0.7), ([4, 4, 4, 5, 6], 0.8)):
            pushes = sum(after > before for before, after in zip(positions, positions[1:]))
            self.assertAlmostEqual(1 - 0.1 * pushes, expected)
        self.check_notes("deep-rl/model-types", r"b_t=\max(b_0,m_t+1)", r"b_{t+1}>b_t", "(2,4)")


if __name__ == "__main__":
    unittest.main()
