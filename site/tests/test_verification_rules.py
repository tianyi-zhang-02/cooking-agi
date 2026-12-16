from pathlib import Path
import re
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import agent_api


def versions(stem):
    for suffix in (".md", ".en.md"):
        yield (ROOT / (stem + suffix)).read_text(encoding="utf-8")


class VerificationRulesTests(unittest.TestCase):
    def test_self_training_checks_are_task_specific(self):
        for source in versions("11-frontier/self-improvement/README"):
            self.assertRegex(source, r"MATH.*?(标准答案|reference answer).*?APPS.*?(测试|tests)")
            self.assertRegex(source, r"R-Zero[^|\n]*(伪标签|pseudo-label)[^|\n]*(错答案|wrong answer)")
            self.assertRegex(source, r"(执行代码|code execution)[^|\n]*2505\.03335[^|\n]*(多数表决|majority voting)[^|\n]*2508\.05004")

    def test_bank_answer_distinguishes_selection_from_voting(self):
        for source in versions("11-frontier/test-time-compute/review"):
            answer, = [body for _, _, _, question, body in agent_api.questions(source)
                       if "best-of-n" in question.lower()]
            rule, example, vote = answer.split("\n\n")
            self.assertRegex(rule, r"(第一个|first).*(等概率|uniformly).*1-\(1-a\)\^N.*pr/a")
            correct, recall = map(float, re.findall(r"\$[pr]=([\d.]+)\$", example))
            rates = re.findall(r"\$f=([\d.]+)\$", example)
            accepted = correct * recall
            limits = [accepted / (accepted + (1 - correct) * float(rate)) for rate in rates]
            self.assertEqual(re.findall(r"\d+\.\d+%", example), [f"{limit:.1%}" for limit in limits[:2]])
            self.assertIn("$1-0.6^N$", example)
            self.assertGreater(limits[0], 0.5)
            self.assertRegex(vote, r"(同一个答案|same answer).*0\.06.*100%.*(最高分|highest score)")

    def test_one_step_reweighting_recovers_target_policy(self):
        for source in versions("learn/rl-timeline"):
            section = source.split("{#trpo}", 1)[1].split("</div>", 1)[0]
            self.assertRegex(section, r"(代理目标|surrogate objective).*(访问|visitation).*KL")
            weights = [float(value) for value in re.findall(r"/0\.5=([\d.]+)\$", section)]
            self.assertEqual([0.5 * weight for weight in weights], [1.0, 0.0])
