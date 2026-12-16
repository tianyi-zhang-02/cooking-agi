import contextlib
import io
import json
import math
from pathlib import Path
import re
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]


def notes(chapter):
    for suffix in (".md", ".en.md"):
        yield (ROOT / (chapter + suffix)).read_text(encoding="utf-8")


def run_example(text, marker):
    blocks = re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)
    snippet, = [block for block in blocks if marker in block]
    namespace = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(snippet, namespace)
    return namespace, output.getvalue().splitlines()


class WorkedComparisons(unittest.TestCase):
    def test_one_negative_changes_two_clip_queries_and_one_siglip_pair(self):
        clip = runpy.run_path(str(ROOT / "00-foundations/code/multimodal_math.py"))
        before = clip["SCORES"]
        after = [row.copy() for row in before]
        after[0][1] = 0.6

        def query_losses(scores):
            return [-clip["log_softmax"](scores[0])[0],
                    -clip["log_softmax"]([row[1] for row in scores])[1]]

        for clip_text, siglip_text in zip(notes("03-multimodal-learning/clip"),
                                         notes("03-multimodal-learning/siglip")):
            example, _ = run_example(siglip_text, "def siglip_loss")
            for index, (old, new) in enumerate(zip(query_losses(before), query_losses(after))):
                positive = example["pair_loss"](before[index][index], True)
                self.assertIn(f"| {old:.3f} | {new:.3f} |", clip_text)
                self.assertIn(f"| {old:.3f} → {new:.3f} | {positive:.3f} → {positive:.3f} |", siglip_text)
            for scores in (before, after):
                self.assertIn(f'{clip["contrastive_loss"](scores):.3f}', clip_text)
            delta = example["siglip_loss"](after) - example["siglip_loss"](before)
            self.assertAlmostEqual(delta, (math.log1p(math.exp(0.6)) - math.log1p(math.exp(0.2))) / 3)
            self.assertIn(f"approx{delta:.3f}", siglip_text)

    def test_superposition_with_and_without_relu(self):
        probability = 0.1
        for text in notes("11-frontier/interpretability/features-and-superposition"):
            expected_relu = expected_linear = 0.0
            for active in range(4):
                mass = math.comb(3, active) * probability**active * (1 - probability)**(3 - active)
                inputs = [1] * active + [0] * (3 - active)
                decoded = [value - 0.5 * (active - value) for value in inputs]
                linear = sum((value - raw)**2 for value, raw in zip(inputs, decoded))
                relu = sum((value - max(0, raw))**2 for value, raw in zip(inputs, decoded))
                row, = [line for line in text.splitlines() if line.startswith(f"| {active} | {mass:.3f} |")]
                self.assertEqual(row.split("|")[3].strip(), f"{relu:g}")
                self.assertEqual(row.split("|")[4].split("=")[-1].strip(" $"), f"{linear:g}")
                expected_relu += mass * relu
                expected_linear += mass * linear
            self.assertIn(f"={expected_relu:.4f}$", text)
            self.assertIn(f"={expected_linear:.3f}$", text)

    def test_correlated_errors_can_still_favor_equal_weights(self):
        for text in notes("00-foundations/ml-math-interview"):
            expression = re.search(r"\(w-([\d.]+)\)\^2\+([\d.]+)", text)
            self.assertIsNotNone(expression)
            center, minimum = map(float, expression.groups())
            self.assertEqual(center, 0.5)
            for weight in (-1, 0, 0.5, 1, 2):
                other = 1 - weight
                variance = weight**2 + other**2 + 2 * 0.5 * weight * other
                self.assertAlmostEqual(variance, (weight - center)**2 + minimum)

    def test_batch_doubling_below_the_critical_size(self):
        batches = (900_000, 1_800_000)
        steps = [10_000 * (1 + 2_000_000 / batch) for batch in batches]
        tokens = [batch * count for batch, count in zip(batches, steps)]
        for text in notes("00-foundations/scaling/hyperparameters"):
            example, = [line for line in text.splitlines() if "0.9M" in line and "1.8M" in line]
            for count in steps:
                self.assertIn(f"{count:,.0f}", example)
            self.assertIn(f"{1 - steps[1] / steps[0]:.1%}", example)
            self.assertIn(f"{tokens[1] / tokens[0] - 1:.0%}", example)

    def test_observability_distinguishes_per_call_and_cumulative_metrics(self):
        for text in notes("07-evaluation/eval-observability"):
            for kind, family in (("histogram", "operation"), ("counter", "usage")):
                prefix = f"gen_ai.client.inference.{family}."
                line, = [line for line in text.splitlines() if prefix + "input_tokens" in line]
                self.assertIn(kind, line)
                self.assertIn(prefix + "output_tokens", line)
                if family == "usage":
                    self.assertIn("gen_ai.token.modality", line)
                    self.assertIn("400", line)

    def test_rag_funnel_counts_hits_and_correct_answers_on_the_same_ids(self):
        hits = set(range(80))
        supported = set(range(55))
        with_guesses = set(range(45)) | set(range(80, 90))
        self.assertEqual(len(supported), len(with_guesses))
        for text in notes("04-search/rag-evidence"):
            self.assertIn(str(len(hits - supported)), text)
            self.assertIn(str(len(hits & with_guesses)), text)
            self.assertIn(str(len(hits - with_guesses)), text)

    def test_compute_scaling_comparisons_keep_their_units(self):
        for text in notes("00-foundations/scaling/README"):
            row, = [line for line in text.splitlines() if "2203.15556#page=8" in line]
            chinchilla, deepseek = row.split("|")[1:3]
            self.assertIn(r"N_{\rm opt}\propto C^a", chinchilla)
            self.assertEqual(re.findall(r"0\.\d+", chinchilla), ["0.46", "0.50"])
            self.assertEqual(re.findall(r"0\.\d+", deepseek), ["0.450", "0.524", "0.578"])
        for text in notes("11-frontier/diffusion-lm/README"):
            row, = [line for line in text.splitlines() if "2410.18514#page=5" in line]
            comparison = row.split("|")[1]
            self.assertRegex(comparison, r"(验证损失|validation loss).*16 (倍训练算力|times the AR training compute)")

    def test_runtime_breaks_ties_in_favor_of_faster_programs(self):
        for text in notes("11-frontier/self-improvement/code-not-weights"):
            pairs = re.findall(r"\((0\.95),(-?\d+)\)", text)
            scores = [(float(rate), int(runtime)) for rate, runtime in pairs]
            self.assertEqual(scores, [(0.95, -20), (0.95, -30)])
            self.assertGreater(scores[0], scores[1])
            self.assertNotRegex(text, r"US\$\d+,.*US\$\d+")

    def test_causal_mask_and_complete_label_scores(self):
        for text in notes("00-foundations/transformer-lab"):
            self.assertIn(r"\frac{QK^\top}{\sqrt{d_k}}+M", text)
        for text in notes("05-post-training/model-adaptation"):
            self.assertIn(r"+\log P(\mathrm{EOS}\mid P,x,c)", text)
            example, _ = run_example(text, "def legal_next_tokens")
            choices = example["legal_next_tokens"]
            labels = (("a",), ("a", "b"))
            self.assertEqual(choices((), labels), {"a"})
            self.assertEqual(choices((), (("A",), ("B",))), {"A", "B"})
            self.assertEqual(choices(("a",), labels), {"<EOS>", "b"})
            self.assertEqual(choices(("a", "b"), labels), {"<EOS>"})

    def test_judge_alert_threshold_is_not_detection_power(self):
        for text in notes("07-evaluation/eval-observability"):
            example, _ = run_example(text, "def judge_monitor")
            corrected, half_width, mde = example["judge_monitor"](1000, 0.87)
            self.assertAlmostEqual(corrected, 0.90)
            cutoff = math.sqrt(2) * half_width
            self.assertEqual(round(100 * cutoff, 2), 3.68)
            self.assertEqual(round(100 * mde, 1), 5.3)
            self.assertIn("3.68", text)
            self.assertIn("5.3", text)
            self.assertAlmostEqual(example["judge_monitor"](1000, 0.87, z_power=0)[2], cutoff)

    def test_judge_cache_distinguishes_task_evidence_and_settings(self):
        request = dict(task="opens?", answer="10", evidence="10 to 18", seed=1)
        for text in notes("07-evaluation/llm-as-a-judge/implementation"):
            example, _ = run_example(text, "def judge_cache_key")
            key = example["judge_cache_key"]
            self.assertEqual(key(request), key(dict(reversed(request.items()))))
            for field, value in (("task", "closes?"), ("evidence", "9 to 18"), ("seed", 2)):
                self.assertNotEqual(key(request), key({**request, field: value}))

    def test_quantization_requires_exact_pairs(self):
        for text in notes("12-infra/quantization/checking-quality"):
            example, _ = run_example(text, "def paired_report")
            paired = example["paired_report"]
            base = {"first": True, "second": False}
            report = paired(base, {"second": False, "first": True})
            self.assertEqual(report["flips"], 0)
            self.assertIsNone(report["ci95"])
            self.assertAlmostEqual(example["r"]["diff"], -4 / 1000)
            self.assertAlmostEqual(example["r"]["flips"], 56 / 1000)
            for before, after in (([], []), ([True], []), ([False], [None]),
                                  (base, {"first": True, "third": False}), (base, [True, False])):
                with self.assertRaises(ValueError):
                    paired(before, after)

    def test_mxfp4_scale_and_clipping(self):
        scale = 2 ** (math.floor(math.log2(3.5)) - math.floor(math.log2(6)))
        self.assertEqual(min(6, 3.5 / scale) * scale, 3)
        for text in notes("12-infra/quantization/formats-and-error"):
            self.assertIn(f"X=2/4={scale}", text)
            self.assertIn(f"3.5/{scale}=7", text)
        for text in notes("12-infra/quantization/review"):
            question, = [line for line in text.splitlines() if "<li>" in line and "MXFP4" in line]
            self.assertRegex(question, r"(?:除以|divides it by).*4.*3\.5.*0\.5")

    def test_serving_lab_timing_matches_actual_prefill_chunks(self):
        queue = runpy.run_path(str(ROOT / "learn/assets/model-labs/serving_queue.py"))
        columns = []
        for policy, chunks in (("serial", [4] * 3), ("chunked", [2] * 6)):
            report, trace = queue["simulate"](queue["fixture"](), policy)
            request = next(row for row in report["requests"] if row["id"] == "long")
            self.assertEqual([action["units"] for tick in trace for action in tick["actions"]
                              if action["request"] == "long" and action["action"] == "prefill"], chunks)
            columns.append(f"{request['ttft_ticks']} / {request['latency_ticks']} ticks")
        for text in notes("15-ai-infrastructure-and-distributed-systems/serving-bench"):
            self.assertIn("| long | " + " | ".join(columns) + " |", text)

    def test_decode_time_ends_at_last_output_not_cache_commit(self):
        weight_ms = 14 / 3.352
        first_ms = 512 * 14 / 989.4
        expected = first_ms + 255 * weight_ms
        answer_ms = first_ms + (64 + 7) * weight_ms
        cache_ms = first_ms + (64 + 8) * weight_ms
        for text in notes("11-frontier/diffusion-lm/decoding-and-speed"):
            example, lines = run_example(text, "ar_time =")
            self.assertAlmostEqual(example["ar_time"], expected)
            self.assertAlmostEqual(example["answer_time"], answer_ms)
            self.assertAlmostEqual(example["cache_ready"], cache_ms)
            self.assertEqual(lines[:3], ["1072 2782 696", "1076", "275 304 308"])
            self.assertIn(f"{expected / answer_ms:.2f}", text)
            self.assertIn(f"| 255 | {expected:,.0f} ms | 1× |", text)
            self.assertIn(f"{989.4 / 3.352 / 8:.2f}", text)
        for text in notes("11-frontier/diffusion-lm/review"):
            self.assertIn(f"{expected:,.0f} ms", text)
            self.assertIn(f"{expected + weight_ms:,.0f} ms", text)
            self.assertIn(f"{answer_ms:.0f} ms", text)
            self.assertIn(f"{cache_ms:.0f} ms", text)

    def test_audit_denominators(self):
        for text in notes("11-frontier/agentic-rl/environments-and-rewards"):
            for population in (25, 40):
                self.assertIn(f"5/{population}={500 / population:g}\\%", text)

    def test_common_crawl_sampling_weight_is_not_corpus_size(self):
        tree = json.loads((ROOT / "site/static/technology-tree-data.json").read_text(encoding="utf-8"))
        link, = [item for item in tree["connections"]
                 if item["from"] == "gpt3" and item["to"] == "common-crawl-2007"]
        for language, units in (("zh", 10), ("en", 1)):
            text = link["description"][language]
            for value in (410, 300, 300 * 0.60):
                self.assertIn(f"{value * units:g}", text)
            self.assertIn(f"{300 * 0.60 / 410:.2f}", text)
