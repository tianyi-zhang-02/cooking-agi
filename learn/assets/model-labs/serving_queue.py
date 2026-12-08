import copy
import math
from collections import Counter


def fixture():
    return {
        "schema_version": 1, "token_budget": 4, "prefill_chunk": 2,
        "max_active": 3, "kv_capacity": 32,
        "requests": [
            {"id": "long", "arrival": 0, "prompt_tokens": 12, "output_tokens": 4},
            {"id": "short-a", "arrival": 1, "prompt_tokens": 2, "output_tokens": 2},
            {"id": "short-b", "arrival": 2, "prompt_tokens": 2, "output_tokens": 2},
            {"id": "cancel", "arrival": 1, "prompt_tokens": 6, "output_tokens": 4, "cancel_at": 4},
        ],
    }


def validate(config):
    for key in ("token_budget", "prefill_chunk", "max_active", "kv_capacity"):
        if type(config[key]) is not int or not 1 <= config[key] <= 100000:
            raise ValueError("Serving budgets must be positive integers")
    if config["max_active"] > config["token_budget"]:
        raise ValueError("This lab reserves one decode unit per active request")
    requests = config["requests"]
    if not isinstance(requests, list) or not requests or len(requests) > 200:
        raise ValueError("Use 1..200 requests")
    seen = set()
    work = 0
    for request in requests:
        if not isinstance(request["id"], str) or not request["id"] or request["id"] in seen:
            raise ValueError("Request IDs must be nonempty and unique")
        seen.add(request["id"])
        for key in ("arrival", "prompt_tokens", "output_tokens"):
            if type(request[key]) is not int or request[key] < (0 if key == "arrival" else 1):
                raise ValueError("Invalid request count")
        if request["arrival"] > 10000:
            raise ValueError("Arrival is outside the simulation range")
        for key in ("cancel_at", "deadline"):
            if key in request and (type(request[key]) is not int or request[key] < request["arrival"]):
                raise ValueError("Cancellation and deadlines cannot precede arrival")
        work += request["prompt_tokens"] + request["output_tokens"]
    if work > 20000:
        raise ValueError("Keep this teaching trace under 20000 token units")


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def simulate(config, policy):
    validate(config)
    if policy not in {"serial", "chunked"}:
        raise ValueError("Unknown scheduling policy")
    requests = sorted(copy.deepcopy(config["requests"]), key=lambda request: (request["arrival"], request["id"]))
    for request in requests:
        request.update(status="waiting", prefilled=0, generated=0, first_token=None, finished=None, admitted=None)
    trace = []
    tick = 0
    peak_reserved = 0
    terminal = {"completed", "cancelled", "expired", "rejected"}
    while any(request["status"] not in terminal for request in requests):
        actions = []
        for request in requests:
            if request["arrival"] > tick or request["status"] in terminal:
                continue
            status = None
            if request.get("cancel_at", math.inf) <= tick:
                status = "cancelled"
            elif request.get("deadline", math.inf) <= tick:
                status = "expired"
            elif request["prompt_tokens"] + request["output_tokens"] > config["kv_capacity"]:
                status = "rejected"
            if status:
                request.update(status=status, finished=tick)
                actions.append({"request": request["id"], "action": status})
        active = [request for request in requests if request["status"] == "active"]
        reserved = sum(request["prompt_tokens"] + request["output_tokens"] for request in active)
        limit = 1 if policy == "serial" else config["max_active"]
        for request in requests:
            needed = request["prompt_tokens"] + request["output_tokens"]
            if request["status"] == "waiting" and request["arrival"] <= tick:
                if len(active) < limit and reserved + needed <= config["kv_capacity"]:
                    request.update(status="active", admitted=tick)
                    active.append(request)
                    reserved += needed
                    actions.append({"request": request["id"], "action": "admit"})
        peak_reserved = max(peak_reserved, reserved)
        budget = config["token_budget"]
        for request in active:
            if request["prefilled"] == request["prompt_tokens"]:
                budget -= 1
                request["generated"] += 1
                if request["first_token"] is None:
                    request["first_token"] = tick + 1
                actions.append({"request": request["id"], "action": "decode", "units": 1})
                if request["generated"] == request["output_tokens"]:
                    request.update(status="completed", finished=tick + 1)
        for request in active:
            remaining = request["prompt_tokens"] - request["prefilled"]
            if request["status"] == "active" and remaining and budget:
                chunk = budget if policy == "serial" else config["prefill_chunk"]
                consumed = min(remaining, budget, chunk)
                request["prefilled"] += consumed
                budget -= consumed
                actions.append({"request": request["id"], "action": "prefill", "units": consumed})
        trace.append({"tick": tick, "actions": actions, "reserved_at_admission": reserved,
                      "used_token_units": config["token_budget"] - budget})
        tick += 1
    for request in requests:
        request["ttft_ticks"] = (request["first_token"] - request["arrival"]) if request["first_token"] is not None else None
        request["latency_ticks"] = request["finished"] - request["arrival"]
    completed = [request for request in requests if request["status"] == "completed"]
    return {
        "policy": policy, "outcomes": dict(Counter(request["status"] for request in requests)),
        "completed_fraction": len(completed) / len(requests), "peak_reserved_tokens": peak_reserved,
        "reserved_at_end": sum(request["prompt_tokens"] + request["output_tokens"]
                               for request in requests if request["status"] == "active"),
        "completed_ttft_p50_ticks": percentile([request["ttft_ticks"] for request in completed], 0.5),
        "completed_ttft_p95_ticks": percentile([request["ttft_ticks"] for request in completed], 0.95),
        "completed_latency_p95_ticks": percentile([request["latency_ticks"] for request in completed], 0.95),
        "requests": requests,
    }, trace


def run(config):
    serial, serial_trace = simulate(config, "serial")
    chunked, chunked_trace = simulate(config, "chunked")
    return {
        "scope": "Deterministic scheduling simulation in token-unit ticks, not GPU time or a vLLM implementation.",
        "serial": serial, "chunked": chunked,
    }, {"serial-trace.jsonl": serial_trace, "chunked-trace.jsonl": chunked_trace}
