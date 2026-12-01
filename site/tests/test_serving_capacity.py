import contextlib
import io
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
PAGE = "06-systems/serving-capacity"


def python_blocks(language=""):
    return re.findall(r"```python\n(.*?)```", (ROOT / f"{PAGE}{language}.md").read_text(), re.S)


class ServingCapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = {}
        cls.output = io.StringIO()
        with contextlib.redirect_stdout(cls.output):
            for block in python_blocks():
                exec(compile(block, PAGE, "exec"), cls.values)

    def test_both_languages_run_the_same_code(self):
        self.assertEqual(python_blocks(), python_blocks(".en"))
        self.assertEqual(len(python_blocks()), 1)

    def test_decode_step_table(self):
        step = self.values["step_s"]
        for batch, milliseconds, each, total in ((1, 2.56, 390, 390), (2, 2.65, 378, 756), (8, 3.15, 317, 2538),
                                                 (16, 3.83, 261, 4182), (32, 5.17, 193, 6185)):
            self.assertAlmostEqual(step(batch) * 1e3, milliseconds, places=2)
            self.assertEqual(round(1 / step(batch)), each)
            self.assertEqual(round(batch / step(batch)), total)
        # decode stays bandwidth-bound even at 32: arithmetic is shorter than the read
        self.assertLess(32 * 2 * self.values["PARAMS"] / self.values["PEAK"], step(32))

    def test_prefill_is_compute_bound(self):
        step, values = self.values["step_s"], self.values
        self.assertAlmostEqual(step(0, 512) * 1e3, 22.3, places=1)
        self.assertGreater(step(0, 512), values["WEIGHTS"] / values["BW"] * 5)

    def test_ceiling_table(self):
        step, ceiling = self.values["step_s"], self.values["ceiling"]
        for slots, share, total, rate in ((2, 169.3, 191.7, 5.2), (8, 50.4, 72.7, 13.7),
                                          (16, 30.6, 52.9, 18.9), (32, 20.7, 43.0, 23.3)):
            self.assertAlmostEqual(128 * step(slots) / slots * 1e3, share, places=1)
            self.assertAlmostEqual((step(0, 512) + 128 * step(slots) / slots) * 1e3, total, places=1)
            self.assertAlmostEqual(ceiling(slots), rate, places=1)

    def test_seed_zero_crossings_quoted_in_the_text(self):
        p99 = self.values["ttft_p99"]
        self.assertAlmostEqual(p99(3.5, 2), 0.96, places=2)
        self.assertAlmostEqual(p99(4, 2), 1.25, places=2)
        self.assertAlmostEqual(p99(12.5, 8), 0.90, places=2)
        self.assertAlmostEqual(p99(13, 8), 1.25, places=2)
        self.assertIn("2 slots: ceiling 5.2 req/s", self.output.getvalue())

    def test_more_slots_keep_more_of_the_ceiling(self):
        p99, ceiling = self.values["ttft_p99"], self.values["ceiling"]
        # at 80% of each ceiling, two slots already miss the 1 s target and eight do not
        self.assertGreater(p99(0.8 * ceiling(2), 2), 1.0)
        self.assertLess(p99(0.8 * ceiling(8), 8), 1.0)


if __name__ == "__main__":
    unittest.main()
