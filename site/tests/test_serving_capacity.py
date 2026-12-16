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

    def test_serial_baseline_counts_first_token_in_prefill(self):
        step, serial_rate = self.values["step_s"], self.values["serial_rate"]
        for slots, share, total, rate in ((2, 168.0, 190.3, 5.3), (8, 50.0, 72.3, 13.8),
                                          (16, 30.4, 52.7, 19.0), (32, 20.5, 42.8, 23.3)):
            self.assertAlmostEqual(127 * step(slots) / slots * 1e3, share, places=1)
            self.assertAlmostEqual(1e3 / serial_rate(slots), total, places=1)
            self.assertAlmostEqual(serial_rate(slots), rate, places=1)
            for language in ("", ".en"):
                source = (ROOT / f"{PAGE}{language}.md").read_text()
                self.assertIn(f"| {slots} | {share} ms | 22.3 ms | {total} ms | {rate}", source)

    def test_one_output_needs_no_decode_round(self):
        original = self.values["N_OUT"]
        try:
            self.values["N_OUT"] = 1
            samples = self.values["ttft_samples"](10000, 1, n=3)
            self.assertEqual([missed for _, missed in samples], [0, 0, 1])
            self.assertAlmostEqual(1 / self.values["serial_rate"](8), self.values["step_s"](0, 512))
        finally:
            self.values["N_OUT"] = original

    def test_waiting_time_and_missed_rounds_are_distinct(self):
        samples = self.values["ttft_samples"](12.5, 8)
        self.assertEqual(len(samples), 2700)
        self.assertEqual(sum(missed >= 2 for _, missed in samples), 1583)
        self.assertIn("near 1 s: 3.1 to 3.7 req/s", self.output.getvalue())
        self.assertIn("near 1 s: 11.3 to 12.8 req/s", self.output.getvalue())

    def test_seed_zero_crossings_quoted_in_the_text(self):
        p99 = self.values["ttft_p99"]
        self.assertAlmostEqual(p99(3.5, 2), 0.96, places=2)
        self.assertAlmostEqual(p99(4, 2), 1.25, places=2)
        self.assertAlmostEqual(p99(12.5, 8), 0.90, places=2)
        self.assertAlmostEqual(p99(13, 8), 1.25, places=2)
        self.assertIn("2 slots: serial baseline 5.3 req/s", self.output.getvalue())

    def test_more_slots_keep_more_of_the_serial_baseline(self):
        p99, baseline = self.values["ttft_p99"], self.values["serial_rate"]
        self.assertGreater(p99(0.8 * baseline(2), 2), 1.0)
        self.assertLess(p99(0.8 * baseline(8), 8), 1.0)


if __name__ == "__main__":
    unittest.main()
