import unittest

from serving_queue import fixture, run


class ServingQueueTests(unittest.TestCase):
    def test_default_trace_matches_the_walkthrough(self):
        report, traces = run(fixture())
        for policy, expected in (("serial", [4, 8, 10]), ("chunked", [7, 5, 6])):
            result = report[policy]
            timings = {row["id"]: row["ttft_ticks"] for row in result["requests"] if row["status"] == "completed"}
            self.assertEqual(timings, dict(zip(("long", "short-a", "short-b"), expected)))
            self.assertEqual(result["outcomes"], {"completed": 3, "cancelled": 1})
            self.assertEqual(result["reserved_at_end"], 0)
            self.assertTrue(traces[policy + "-trace.jsonl"])
