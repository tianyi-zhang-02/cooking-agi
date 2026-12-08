import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import platform
import sqlite3


import data_recipe_lab as DATA
import experiment_checks as EVAL
import review_queue_lab as QUEUE
import retrieval_index as RETRIEVAL
import training_recovery as TRAINING
import serving_queue as SERVING


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def fixture(project):
    if project in {"retrieval", "training", "serving"}:
        return {"retrieval": RETRIEVAL, "training": TRAINING, "serving": SERVING}[project].fixture()
    if project == "data":
        return {
            "schema_version": 1,
            "rows": DATA.example_rows(),
            "baseline": dict(zip(["q1", "q2", "q3", "q4", "q5", "q6"], [0, 0, 1, 1, 1, 1])),
            "candidate": dict(zip(["q1", "q2", "q3", "q4", "q5", "q6"], [1, 1, 1, 1, 0, 1])),
            "slices": {"q1": "routine", "q2": "routine", "q3": "routine",
                       "q4": "routine", "q5": "missing-evidence", "q6": "missing-evidence"},
            "required_slices": ["routine", "missing-evidence"],
        }
    if project == "receipt":
        return {
            "schema_version": 1,
            "requests": [
                {"id": "receipt-a", "image_revision": "full-v1",
                 "visible_lines": ["SUBTOTAL 12.00", "TAX 1.20", "TOTAL 13.20"]},
                {"id": "receipt-b", "image_revision": "top-v1",
                 "visible_lines": ["SUBTOTAL 12.00"]},
            ],
            "responses": [
                {"id": "receipt-b", "image_revision": "top-v1",
                 "subtotal": "12.00", "tax": "1.20", "total": "13.20"},
                {"id": "receipt-a", "image_revision": "full-v1",
                 "subtotal": "12.00", "tax": "1.20", "total": "13.20"},
            ],
        }
    if project == "review":
        return {
            "schema_version": 1, "budget": 1600,
            "simulate_snapshot_change": True, "duplicate_delivery": True,
            "batch": {"tokens": [2, 5, 9, 1, 1], "attention_mask": [1, 1, 1, 1, 0],
                      "labels": [-100, -100, 9, -100, -100], "eos_id": 1},
        }
    raise ValueError("Unknown project")


def run_data(config):
    rows = config["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Need nonempty rows")
    for row in rows:
        if not all(isinstance(row.get(key), str) and row[key].strip()
                   for key in ("id", "family", "split", "target")):
            raise ValueError("Sample fields must be nonempty strings")
        if row["split"] not in {"train", "dev", "test"}:
            raise ValueError("Unknown split")
        if type(row.get("tokens")) is not int or row["tokens"] <= 0:
            raise ValueError("tokens must be a positive integer")
        for key in ("request_at", "evidence_available_at"):
            if key in row and (type(row[key]) is not int or row[key] < 0):
                raise ValueError("Fixture timestamps must be nonnegative integers")
    audit = DATA.audit_rows(rows)
    accepted = [row for row in rows if row["id"] in audit["accepted"]]
    evaluation = EVAL.paired_report(config["baseline"], config["candidate"], config["slices"])
    required = config["required_slices"]
    if not isinstance(required, list) or not required or any(not isinstance(name, str) for name in required):
        raise ValueError("Need required evaluation slices")
    blockers = []
    if audit["quarantined"]:
        blockers.append("unresolved_quarantine")
    partitions = Counter(row["split"] for row in accepted)
    if not partitions["train"] or not partitions["test"]:
        blockers.append("missing_train_or_test")
    for name in required:
        group = evaluation["slices"].get(name)
        if group is None:
            blockers.append(f"missing_slice:{name}")
        elif group["delta"] < 0:
            blockers.append(f"slice_regression:{name}")
    if evaluation["overall"]["delta"] < 0:
        blockers.append("overall_regression")
    return {
        "scope": "Synthetic dataset audit and stored outcomes; no model is trained or evaluated here.",
        "audit": audit, "evaluation": evaluation,
        "partitions": dict(partitions), "blockers": blockers, "gate_passed": not blockers,
    }, {f"{split}.jsonl": [row for row in accepted if row["split"] == split]
        for split in ("train", "dev", "test")}


def money(value):
    if not isinstance(value, str):
        raise ValueError("Amounts must be decimal strings")
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Invalid amount") from error
    if not amount.is_finite() or amount < 0 or amount > 1000000 or amount.as_tuple().exponent < -2:
        raise ValueError("Use finite, nonnegative amounts with at most two decimal places")
    return amount


def index_records(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Need nonempty records")
    indexed = {}
    for row in rows:
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in indexed:
            raise ValueError("Missing or duplicate request ID")
        indexed[identifier] = row
    return indexed


def run_receipt(config):
    requests = index_records(config["requests"])
    responses = index_records(config["responses"])
    if requests.keys() != responses.keys():
        raise ValueError("Missing or unexpected response IDs")
    results = []
    for identifier, request in requests.items():
        response = responses[identifier]
        if not isinstance(request.get("image_revision"), str) or not request["image_revision"]:
            raise ValueError("Need image_revision")
        lines = request["visible_lines"]
        if not isinstance(lines, list) or any(not isinstance(line, str) for line in lines):
            raise ValueError("visible_lines must be strings")
        reasons = []
        if response.get("image_revision") != request["image_revision"]:
            reasons.append("stale_image_revision")
        amounts = {}
        for field in ("subtotal", "tax", "total"):
            try:
                amounts[field] = money(response.get(field))
            except ValueError:
                reasons.append(f"invalid_or_missing:{field}")
                continue
            expected_line = f"{field.upper()} {amounts[field]:.2f}"
            if expected_line not in lines:
                reasons.append(f"unsupported:{field}")
        if len(amounts) == 3 and amounts["subtotal"] + amounts["tax"] != amounts["total"]:
            reasons.append("amounts_do_not_add_up")
        results.append({"id": identifier, "image_revision": request["image_revision"],
                        "route": "review" if reasons else "accept", "reasons": reasons,
                        "total": f"{amounts['total']:.2f}" if not reasons else None})
    return {
        "scope": "Synthetic OCR text and extraction fixtures, not OCR/VLM inference or accuracy results.",
        "results": results, "counts": dict(Counter(row["route"] for row in results)),
    }, {"accepted.jsonl": [row for row in results if row["route"] == "accept"],
        "review.jsonl": [row for row in results if row["route"] == "review"]}


def inspect_batch(batch):
    tokens, mask, labels = (batch[key] for key in ("tokens", "attention_mask", "labels"))
    if not all(isinstance(values, list) and values for values in (tokens, mask, labels)):
        raise ValueError("Need nonempty token, mask and label lists")
    if not len(tokens) == len(mask) == len(labels):
        raise ValueError("Batch arrays must align")
    if any(type(value) is not int for value in tokens + mask + labels) or any(value not in (0, 1) for value in mask):
        raise ValueError("Use integer tokens and labels and a binary mask")
    real_eos = [index for index, token in enumerate(tokens) if mask[index] and token == batch["eos_id"]]
    if not real_eos:
        raise ValueError("This exercise requires a real EOS token")
    eos_errors = [index for index in real_eos if labels[index] != batch["eos_id"]]
    pad_errors = [index for index, visible in enumerate(mask) if not visible and labels[index] != -100]
    return {
        "eos": {"location": "batch.labels", "claim": "Real EOS targets remain supervised",
                "evidence": f"real_eos_positions={real_eos}; bad_positions={eos_errors}",
                "passed": not eos_errors},
        "padding": {"location": "batch.labels", "claim": "Padding targets are ignored",
                    "evidence": f"bad_padding_positions={pad_errors}", "passed": not pad_errors},
    }


def run_review(config):
    for key in ("simulate_snapshot_change", "duplicate_delivery"):
        if type(config[key]) is not bool:
            raise ValueError("Scenario switches must be booleans")
    findings = inspect_batch(config["batch"])
    current = digest(config["batch"])
    dispatched = "older-snapshot" if config["simulate_snapshot_change"] else current
    queue = QUEUE.ReviewQueue(dispatched, config["budget"])
    first = queue.start("eos", 500)
    second = queue.start("padding", 500)
    queue.snapshot = current
    if first:
        state = queue.finish("eos", first, 180, findings["eos"])
        if config["duplicate_delivery"]:
            queue.finish("eos", first, 180, findings["eos"])
        if state == "stale":
            retry = queue.start("eos", 500)
            if retry:
                queue.finish("eos", retry, 300, findings["eos"])
    if second:
        state = queue.finish("padding", second, 200, findings["padding"])
        if state == "stale":
            retry = queue.start("padding", 500)
            if retry:
                queue.finish("padding", retry, 280, findings["padding"])
    current_findings = {row["task"]: row for row in queue.findings if row["snapshot"] == current}
    missing = sorted(findings.keys() - current_findings.keys())
    failed = sorted(task for task, row in current_findings.items() if not row["passed"])
    return {
        "scope": "Two deterministic checks, simulated worker deliveries and token costs; no LLM calls.",
        "snapshot": current, "trace": queue.trace, "spent": queue.spent,
        "reserved": queue.reserved, "remaining": queue.budget - queue.spent - queue.reserved,
        "missing_checks": missing, "failed_checks": failed,
        "gate_passed": not missing and not failed,
    }, {"findings.jsonl": queue.findings}


RUNNERS = {"data": run_data, "receipt": run_receipt, "review": run_review,
           "retrieval": RETRIEVAL.run, "training": TRAINING.run, "serving": SERVING.run}


def run(project, config):
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Expected fixture schema_version=1")
    return RUNNERS[project](config)


def write_run(project, config, destination):
    report, outputs = run(project, config)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    artifacts = {"input.json": config, "report.json": report}
    for name, value in artifacts.items():
        (destination / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for name, value in outputs.items():
        if isinstance(value, bytes):
            (destination / name).write_bytes(value)
        elif name.endswith(".json"):
            (destination / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        else:
            (destination / name).write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in value))
    manifest = {"schema_version": 1, "project": project, "python": platform.python_version(),
                "input_sha256": digest(config),
                "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(destination.iterdir())}}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Offline teaching projects; no network or model downloads.")
    parser.add_argument("project", choices=RUNNERS)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.input.read_text()) if args.input else fixture(args.project)
        report = write_run(args.project, config, args.output)
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as error:
        parser.exit(2, f"Cannot run lab: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
