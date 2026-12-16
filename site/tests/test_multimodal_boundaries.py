from pathlib import Path
import re
import unittest


FOLDER = Path(__file__).resolve().parents[2] / "03-multimodal-learning"


class MultimodalBoundaryTests(unittest.TestCase):
    def test_positive_logit_and_shared_bias_have_opposite_gradients(self):
        for suffix in (".md", ".en.md"):
            with self.subTest(suffix=suffix):
                source = (FOLDER / ("siglip" + suffix)).read_text()
                namespace = {}
                for block in re.findall(r"```python\n(.*?)```", source, re.S):
                    exec(block, namespace)
                loss = namespace["siglip_loss"]
                delta = 1e-5
                positive = [[0.0] * 4 for _ in range(4)]
                positive[0][0] = delta
                baseline = loss([[0.0] * 4 for _ in range(4)])
                self.assertLess(loss(positive), baseline)
                shared = loss([[delta] * 4 for _ in range(4)])
                lowered = loss([[-delta] * 4 for _ in range(4)])
                self.assertAlmostEqual((shared - lowered) / (2 * delta), 1.0)
                self.assertIn(r"4\times0.5-1=1", source)

    def test_playback_buffer_only_delays_audible_response(self):
        ready = 160 + 30 + 90 + 20
        for suffix, packet, audible in (
            (".md", "首包延迟", "首听延迟"),
            (".en.md", "First-packet latency", "Time to first audible response"),
        ):
            with self.subTest(suffix=suffix):
                source = (FOLDER / ("omni-streaming" + suffix)).read_text()
                rows = dict(re.findall(r"^\| ([^|\n]+) \| ([^|\n]+) \|$", source, re.M))
                self.assertIn(f"160 + 30 + 90 + 20 = **{ready} ms**", rows[packet])
                self.assertIn(f"{ready} + 40 = **{ready + 40} ms**", rows[audible])


if __name__ == "__main__":
    unittest.main()
