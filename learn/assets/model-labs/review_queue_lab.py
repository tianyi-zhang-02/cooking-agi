import json


class ReviewQueue:
    def __init__(self, snapshot, budget):
        if type(budget) is not int or budget <= 0:
            raise ValueError("Budget must be a positive integer")
        self.snapshot = snapshot
        self.budget = budget
        self.reserved = 0
        self.spent = 0
        self.attempts = {}
        self.latest = {}
        self.cancelled = False
        self.findings = []
        self.trace = []

    def start(self, task, cap):
        if type(cap) is not int or cap <= 0:
            raise ValueError("Cap must be a positive integer")
        previous = self.latest.get(task)
        if previous and self.attempts[(task, previous)]["state"] == "running":
            raise ValueError("Settle the running attempt before retrying")
        if self.cancelled or self.spent + self.reserved + cap > self.budget:
            self.trace.append(f"{task}: dispatch denied")
            return None
        attempt = (previous or 0) + 1
        self.latest[task] = attempt
        self.attempts[(task, attempt)] = {
            "state": "running", "cap": cap, "snapshot": self.snapshot,
        }
        self.reserved += cap
        self.trace.append(f"{task}/{attempt}: reserved {cap}")
        return attempt

    def finish(self, task, attempt, used, finding=None, failed=False):
        record = self.attempts[(task, attempt)]
        if record["state"] != "running":
            self.trace.append(f"{task}/{attempt}: duplicate ignored")
            return "duplicate"
        if type(used) is not int or not 0 <= used <= record["cap"]:
            raise ValueError("Usage must fit the pre-enforced attempt cap")
        self.reserved -= record["cap"]
        self.spent += used
        if failed:
            state = "failed"
        elif self.cancelled:
            state = "cancelled"
        elif record["snapshot"] != self.snapshot:
            state = "stale"
        elif not isinstance(finding, dict) or not all(
                isinstance(finding.get(key), str) and finding[key].strip()
                for key in ("location", "claim", "evidence")):
            state = "invalid"
        else:
            state = "accepted"
            self.findings.append(dict(finding, task=task, attempt=attempt,
                                      snapshot=record["snapshot"]))
        record["state"] = state
        self.trace.append(f"{task}/{attempt}: {state}, used {used}")
        return state


def run_example():
    queue = ReviewQueue("snapshot-a", 1600)
    finding = {"location": "labels", "claim": "EOS label was masked",
               "evidence": "fixture: real EOS has label -100"}
    queue.start("facts", 500)
    queue.start("code", 500)
    queue.finish("facts", 1, 180, failed=True)
    queue.start("facts", 500)
    queue.finish("code", 1, 320, finding)
    queue.finish("code", 1, 320, finding)
    queue.snapshot = "snapshot-b"
    queue.finish("facts", 2, 260, finding)
    queue.start("facts", 500)
    queue.finish("facts", 3, 300, finding)
    queue.start("language", 600)
    return {"scope": "deterministic coordinator fixture, not live LLM agents",
            "trace": queue.trace, "spent": queue.spent, "reserved": queue.reserved,
            "remaining": queue.budget - queue.spent - queue.reserved,
            "accepted_by_snapshot": {
                snapshot: sum(item["snapshot"] == snapshot for item in queue.findings)
                for snapshot in ("snapshot-a", "snapshot-b")}}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
