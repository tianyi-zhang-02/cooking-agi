from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
CHAPTER = "12-infra/quantization/formats-and-error"
PTQ = "12-infra/quantization/weight-only-and-ptq"


def note_text(chapter, suffix):
    return (ROOT / (chapter + suffix)).read_text(encoding="utf-8")


def example_namespace(suffix, chapter=CHAPTER):
    namespace = {}
    for block in re.findall(r"```python\n(.*?)```", note_text(chapter, suffix), re.S):
        exec(compile(block, chapter + suffix, "exec"), namespace)
    return namespace


def e4m3_positive_grid():
    grid = []
    for code in range(127):
        exponent, mantissa = divmod(code, 8)
        value = mantissa * 2 ** -9 if exponent == 0 else (1 + mantissa / 8) * 2 ** (exponent - 7)
        grid.append((code, value))
    return grid


def round_e4m3(value):
    _, rounded = min(
        e4m3_positive_grid(),
        key=lambda item: (abs(item[1] - abs(value)), item[0] % 2),
    )
    return -rounded if value < 0 else rounded


class QuantizationReviewTests(unittest.TestCase):
    def test_gptq_compensates_before_removing_the_first_column(self):
        for suffix in (".md", ".en.md"):
            source = note_text(PTQ, suffix)
            example = example_namespace(suffix, PTQ)
            first, second = example["w"]
            adjusted = second + (first - example["q1"]) * example["h12"] / example["h22"]
            self.assertEqual(example["quant"](adjusted), 0.5)
            self.assertLess(source.index(r"| $\{1,2\}$"), source.index(r"| $\{2\}$"))
            self.assertIn(fr"{second}\to{adjusted:.3f}", source)
            self.assertIn(fr"{adjusted:.3f}\to0.5", source)

    def test_awq_scaling_can_increase_error_at_a_fixed_step(self):
        for suffix in (".md", ".en.md"):
            source = note_text(PTQ, suffix)
            scale = 1.6
            restored = round(scale) / scale
            self.assertGreater(abs(restored - 1), 0)
            self.assertIn(f"{round(scale)}/{scale}={restored}", source)
            self.assertIn("平均绝对" if suffix == ".md" else "mean absolute", source)

    def test_awq_five_point_grid_misses_scale_two(self):
        weights = [0.9, 0.2, -0.35, 0.5]
        magnitudes = [1, 8, 1, 1]
        for suffix in (".md", ".en.md"):
            source = note_text(PTQ, suffix)
            quantize = example_namespace(suffix)["quantize_sym"]
            errors = {}
            for alpha in (0, 0.25, 0.5, 0.75, 1, 1 / 3):
                scales = [value ** alpha for value in magnitudes]
                step, _, restored = quantize([weight * scale for weight, scale in zip(weights, scales)])
                errors[alpha] = sum(((weight - value / scale) * magnitude) ** 2
                                    for weight, value, scale, magnitude in zip(weights, restored, scales, magnitudes))
                if alpha != 1 / 3:
                    self.assertIn(f"| {alpha} | {scales[1]:.3g} | {step:.4f} | {errors[alpha]:.4f} |", source)
            self.assertLess(errors[1 / 3], errors[0.75])
            self.assertIn(r"$\alpha=1/3$", source)
            self.assertIn(f"{errors[1 / 3]:.4f}", source)
            self.assertIn(f"{1.6 / 0.9 - 1:.0%}", source)

    def test_replay_improves_auc_without_changing_the_top_five(self):
        original = list(range(20))
        replay = original.copy()
        replay.insert(7, replay.pop())
        self.assertEqual(original[:5], replay[:5])
        for suffix in (".md", ".en.md"):
            source = note_text("14-production-ml-and-recs/data-and-experiments", suffix)
            self.assertIn("20 条曝光" if suffix == ".md" else "20 impressions", source)
            for order in (original, replay):
                pairs = len(order) - 1 - order.index(original[-1])
                self.assertIn(f"{pairs}/19$", source)

    def test_kv_grouping_example_uses_a_real_minimum_offset(self):
        keys = [[0.4, -0.2, 9.0, 0.1], [-0.3, 0.5, 11.0, -0.4],
                [0.2, -0.6, 10.0, 0.3], [0.5, 0.1, 12.0, -0.2]]
        query = [1, 1, 0.1, 1]

        def quantize(values):
            lower = min(values)
            scale = (max(values) - lower) / 3
            return [lower + scale * round((value - lower) / scale) for value in values]

        def scores(matrix):
            return [sum(value * weight for value, weight in zip(row, query)) for row in matrix]

        per_token = [quantize(row) for row in keys]
        per_channel = list(zip(*(quantize(column) for column in zip(*keys))))
        for observed, expected in zip(scores(keys), [1.2, 0.9, 0.9, 1.6]):
            self.assertAlmostEqual(observed, expected)
        for observed, expected in zip(scores(per_token), [0.3, -0.1, -0.8, 0.6]):
            self.assertAlmostEqual(observed, expected)
        for observed, expected in zip(scores(per_channel), [1.2333333333, 0.9, 0.9333333333, 1.6666666667]):
            self.assertAlmostEqual(observed, expected)
        for suffix in (".md", ".en.md"):
            integer_zero_point = example_namespace(suffix)["quantize_asym"]
            self.assertAlmostEqual(scores([integer_zero_point(keys[0], 2)[3]])[0], 0.92)
            source = note_text("12-infra/quantization/fp8-and-kv-cache", suffix)
            self.assertIn(r"\hat{x}=x_{\min}+s", source)
            self.assertIn("zero-point", source)

    def test_bilingual_examples_are_identical_and_execute(self):
        blocks = [
            re.findall(r"```python\n(.*?)```", note_text(CHAPTER, suffix), re.S)
            for suffix in (".md", ".en.md")
        ]
        self.assertTrue(blocks[0])
        self.assertEqual(*blocks)
        for suffix in (".md", ".en.md"):
            with self.subTest(suffix=suffix):
                self.assertIn("quantize_asym", example_namespace(suffix))

    def test_zero_point_is_representable_for_one_sided_and_constant_ranges(self):
        cases = ([1.0, 2.0], [-2.0, -1.0], [-2.0, 3.0], [2.0, 2.0], [-2.0], [0.0, 0.0])
        for suffix in (".md", ".en.md"):
            quantize = example_namespace(suffix)["quantize_asym"]
            for values in cases:
                for bits in (2, 4, 8):
                    with self.subTest(suffix=suffix, values=values, bits=bits):
                        scale, zero_point, codes, restored = quantize(values, bits)
                        maximum_code = 2 ** bits - 1
                        self.assertGreater(scale, 0)
                        self.assertIsInstance(zero_point, int)
                        self.assertTrue(0 <= zero_point <= maximum_code)
                        zero_code = max(0, min(maximum_code, round(0 / scale) + zero_point))
                        self.assertEqual(scale * (zero_code - zero_point), 0)
                        self.assertTrue(all(0 <= code <= maximum_code for code in codes))
                        self.assertEqual(quantize(values + [0.0], bits)[:2], (scale, zero_point))
                        for value, estimate in zip(values, restored):
                            self.assertLessEqual(abs(value - estimate), scale / 2 + 1e-12)

    def test_unextended_positive_range_reproduces_the_reported_failure(self):
        scale = (2 - 1) / 15
        zero_point = round(-1 / scale)
        zero_code = max(0, min(15, round(0 / scale) + zero_point))
        self.assertEqual(zero_point, -15)
        self.assertEqual(scale * (zero_code - zero_point), 1)
        for suffix in (".md", ".en.md"):
            self.assertEqual(example_namespace(suffix)["quantize_sym"]([0.0, 0.0])[2], [0.0, 0.0])

    def test_outlier_mse_uses_matching_populations(self):
        weights = [0.12, -0.53, 0.88, -0.07, 0.31, 1.40, -0.95, 0.02]
        outlier_weights = weights[:5] + [14.0] + weights[6:]
        for suffix in (".md", ".en.md"):
            namespace = example_namespace(suffix)
            original = namespace["quantize_sym"](weights)[2]
            changed = namespace["quantize_sym"](outlier_weights)[2]
            errors_before = [(value - estimate) ** 2 for value, estimate in zip(weights, original)]
            errors_after = [(value - estimate) ** 2 for value, estimate in zip(outlier_weights, changed)]
            self.assertAlmostEqual(errors_before[5], 0)
            self.assertAlmostEqual(errors_after[5], 0)
            self.assertAlmostEqual(sum(errors_before) / 8, 0.0042)
            self.assertAlmostEqual(sum(errors_after) / 8, 0.2592)
            self.assertAlmostEqual(sum(errors_before) / 7, 0.0048)
            self.assertAlmostEqual(sum(errors_after) / 7, 0.2962285714285714)
            self.assertAlmostEqual(sum(errors_after) / sum(errors_before), 61.71428571428571)
            for chapter in (CHAPTER, "12-infra/quantization/review"):
                source = note_text(chapter, suffix)
                for number in ("0.0048", "0.29623", "0.2592", "61.7"):
                    self.assertIn(number, source)
                self.assertNotRegex(source, r"seventy|七十")

    def test_e4m3_relative_bound_in_normal_unclipped_intervals(self):
        grid = e4m3_positive_grid()
        self.assertEqual(grid[1][1], 2 ** -9)
        self.assertEqual(grid[8][1], 2 ** -6)
        self.assertEqual(grid[-1][1], 448)
        for (_, lower), (_, upper) in zip(grid[8:-1], grid[9:]):
            for fraction in (0.25, 0.5, 0.75):
                for sign in (-1, 1):
                    value = sign * (lower + fraction * (upper - lower))
                    relative_error = abs(round_e4m3(value) - value) / abs(value)
                    self.assertLessEqual(relative_error, 1 / 16)

    def test_subnormal_underflow_and_clipping_are_not_bounded_by_six_percent(self):
        self.assertEqual(round_e4m3(0.001), 2 ** -9)
        self.assertAlmostEqual(abs(round_e4m3(0.001) - 0.001) / 0.001, 0.953125)
        self.assertEqual(round_e4m3(0.0001), 0)
        self.assertEqual(abs(round_e4m3(0.0001) - 0.0001) / 0.0001, 1)
        self.assertGreater(abs(round_e4m3(1000) - 1000) / 1000, 1 / 16)
        for suffix in (".md", ".en.md"):
            for chapter in (CHAPTER, "12-infra/quantization/review"):
                source = note_text(chapter, suffix)
                for qualifier in ("normal range", "subnormal", "95.3125%", "100%"):
                    self.assertIn(qualifier, source.lower())

    def test_kivi_layout_is_attributed_and_quarot_is_a_counterexample(self):
        for suffix in (".md", ".en.md"):
            for chapter in ("12-infra/quantization/fp8-and-kv-cache", "12-infra/quantization/review"):
                source = note_text(chapter, suffix)
                self.assertIn("KIVI", source)
                self.assertIn("QuaRot", source)
                self.assertIn("kernel", source)
                self.assertNotIn("keys must be quantized per channel", source)
                if suffix == ".en.md":
                    self.assertRegex(source, r"within each token and head")
                else:
                    self.assertIn("每个 token、每个 head 内", source)


if __name__ == "__main__":
    unittest.main()
