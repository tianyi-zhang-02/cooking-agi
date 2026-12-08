import json


def example_rows():
    return [
        {"id": "a1", "family": "refund-01", "split": "train", "target": "finance", "tokens": 20},
        {"id": "a2", "family": "parcel-01", "split": "train", "target": "logistics", "tokens": 20},
        {"id": "a3", "family": "unknown-01", "split": "train", "target": "clarify", "tokens": 200},
        {"id": "a4", "family": "refund-01", "split": "test", "target": "finance", "tokens": 20},
        {"id": "a5", "family": "parcel-02", "split": "test", "target": "logistics", "tokens": 20},
        {"id": "a6", "family": "refund-03", "split": "train", "target": "refund_team", "tokens": 20},
        {"id": "a7", "family": "refund-04", "split": "train", "target": "finance", "tokens": 20,
         "evidence_available_at": 20, "request_at": 10},
        {"id": "a8", "family": "unknown-02", "split": "train", "target": "finance", "tokens": 20,
         "review": "label_needs_review"},
    ]


def audit_rows(rows):
    allowed_targets = {"finance", "logistics", "clarify"}
    memberships = {}
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError("Duplicate sample ID")
        seen.add(row["id"])
        memberships.setdefault(row["family"], set()).add(row["split"])
    accepted = []
    quarantined = []
    for row in rows:
        reasons = []
        if len(memberships[row["family"]]) > 1:
            reasons.append("cross_split_family")
        if row["target"] not in allowed_targets:
            reasons.append("unknown_target")
        if row.get("evidence_available_at", 0) > row.get("request_at", 0):
            reasons.append("future_evidence")
        if row.get("review") == "label_needs_review":
            reasons.append("label_needs_review")
        if reasons:
            quarantined.append({"id": row["id"], "reasons": reasons})
        else:
            accepted.append(row["id"])
    return {"accepted": accepted, "quarantined": quarantined}


def token_mixture(counts, lengths):
    if not counts or counts.keys() != lengths.keys():
        raise ValueError("Groups must match")
    for values in (counts, lengths):
        if any(type(value) is not int or value <= 0 for value in values.values()):
            raise ValueError("Counts and lengths must be positive integers")
    total = sum(counts[group] * lengths[group] for group in counts)
    return {group: counts[group] * lengths[group] / total for group in counts}


def paired_counts(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("Paired sample IDs must match")
    if any(type(value) is not bool for value in [*before.values(), *after.values()]):
        raise ValueError("Use explicit success/failure labels")
    return {
        "both_pass": sum(before[key] and after[key] for key in before),
        "fixed": sum(not before[key] and after[key] for key in before),
        "regressed": sum(before[key] and not after[key] for key in before),
        "both_fail": sum(not before[key] and not after[key] for key in before),
    }


def run_example():
    return {
        "scope": "synthetic audit and arithmetic, not measured model quality",
        "audit": audit_rows(example_rows()),
        "target_token_shares": token_mixture({"routine": 80, "clarify": 20},
                                              {"routine": 20, "clarify": 200}),
        "paired": paired_counts(
            {"one": True, "two": True, "three": False, "four": False},
            {"one": True, "two": False, "three": True, "four": False}),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
