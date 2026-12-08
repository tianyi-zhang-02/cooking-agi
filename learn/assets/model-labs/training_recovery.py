import copy
import hashlib
import json
import math
import random


def fixture():
    return {
        "schema_version": 1, "seed": 17, "learning_rate": 0.04, "momentum": 0.8,
        "batch_size": 3, "steps": 40, "interrupt_after": 7,
        "train": [[value / 6, 1.7 * value / 6 + 0.3] for value in range(-6, 6)],
        "evaluation": [[value / 10, 1.7 * value / 10 + 0.3] for value in (-9, -7, -1, 3, 7, 11)],
    }


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(config):
    for name in ("seed", "batch_size", "steps", "interrupt_after"):
        if type(config[name]) is not int:
            raise ValueError("Training counts and seed must be integers")
    if not 1 <= config["interrupt_after"] < config["steps"] <= 10000:
        raise ValueError("Require 1 <= interrupt_after < steps <= 10000")
    if not finite_number(config["learning_rate"]) or not 0 < config["learning_rate"] <= 1:
        raise ValueError("learning_rate must be finite and in (0, 1]")
    if not finite_number(config["momentum"]) or not 0 <= config["momentum"] < 1:
        raise ValueError("momentum must be in [0, 1)")
    for split in ("train", "evaluation"):
        rows = config[split]
        if not isinstance(rows, list) or not rows or len(rows) > 10000 or any(
                not isinstance(row, list) or len(row) != 2 or not all(finite_number(value) for value in row)
                for row in rows):
            raise ValueError("Use nonempty finite [feature, target] rows")
    if not 1 <= config["batch_size"] <= len(config["train"]):
        raise ValueError("batch_size must fit the training data")


def training_signature(config):
    fields = ("seed", "learning_rate", "momentum", "batch_size", "train")
    encoded = json.dumps({key: config[key] for key in fields}, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def initial_state(config):
    return {"schema_version": 1, "signature": training_signature(config),
            "weight": 0.0, "bias": 0.0, "velocity_weight": 0.0, "velocity_bias": 0.0,
            "step": 0, "order": list(range(len(config["train"]))), "cursor": len(config["train"]),
            "rng_state": json.loads(json.dumps(random.Random(config["seed"]).getstate()))}


def restore(config, state):
    state = copy.deepcopy(state)
    if type(state.get("schema_version")) is not int or state["schema_version"] != 1:
        raise ValueError("Unsupported checkpoint schema")
    if state.get("signature") != training_signature(config):
        raise ValueError("Checkpoint data or training configuration changed")
    if any(not finite_number(state.get(key)) for key in ("weight", "bias", "velocity_weight", "velocity_bias")):
        raise ValueError("Checkpoint parameters must be finite")
    count = len(config["train"])
    if (not isinstance(state.get("order"), list) or
            any(type(index) is not int for index in state["order"]) or
            sorted(state["order"]) != list(range(count))):
        raise ValueError("Checkpoint sampler order must be a permutation")
    if type(state.get("cursor")) is not int or not 0 <= state["cursor"] <= count:
        raise ValueError("Invalid sampler cursor")
    if type(state.get("step")) is not int or not 0 <= state["step"] <= 10000:
        raise ValueError("Invalid optimizer step")
    generator = random.Random()
    try:
        version, internal, gaussian = state["rng_state"]
        generator.setstate((version, tuple(internal), gaussian))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid RNG state") from error
    return state, generator


def train(config, until, checkpoint=None):
    validate(config)
    state, generator = restore(config, initial_state(config) if checkpoint is None else checkpoint)
    if type(until) is not int or not state["step"] <= until <= config["steps"]:
        raise ValueError("until must follow the saved step and fit the configured run")
    trace = []
    while state["step"] < until:
        if state["cursor"] == len(state["order"]):
            generator.shuffle(state["order"])
            state["cursor"] = 0
        indices = state["order"][state["cursor"]:state["cursor"] + config["batch_size"]]
        batch = [config["train"][index] for index in indices]
        residuals = [state["weight"] * feature + state["bias"] - target for feature, target in batch]
        gradient_weight = 2 * sum(residual * row[0] for residual, row in zip(residuals, batch)) / len(batch)
        gradient_bias = 2 * sum(residuals) / len(batch)
        rate = config["learning_rate"] / (1 + state["step"] / 20)
        state["velocity_weight"] = config["momentum"] * state["velocity_weight"] + gradient_weight
        state["velocity_bias"] = config["momentum"] * state["velocity_bias"] + gradient_bias
        state["weight"] -= rate * state["velocity_weight"]
        state["bias"] -= rate * state["velocity_bias"]
        if not all(finite_number(state[key]) for key in ("weight", "bias", "velocity_weight", "velocity_bias")):
            raise ValueError("Training diverged to nonfinite state")
        state["cursor"] += len(indices)
        state["step"] += 1
        trace.append({"step": state["step"], "sample_indices": indices, "learning_rate": rate,
                      "batch_mse_before_update": sum(residual * residual for residual in residuals) / len(batch),
                      "weight": state["weight"], "bias": state["bias"]})
    state["rng_state"] = json.loads(json.dumps(generator.getstate()))
    return state, trace


def evaluate(state, rows):
    return sum((state["weight"] * feature + state["bias"] - target) ** 2 for feature, target in rows) / len(rows)


def run(config):
    validate(config)
    uninterrupted, full_trace = train(config, config["steps"])
    saved, _ = train(config, config["interrupt_after"])
    loaded = json.loads(json.dumps(saved, allow_nan=False))
    resumed, resumed_trace = train(config, config["steps"], loaded)
    warm = initial_state(config)
    warm.update(weight=loaded["weight"], bias=loaded["bias"], step=loaded["step"])
    warm_result, warm_trace = train(config, config["steps"], warm)
    return {
        "scope": "Actual scalar regression with momentum on synthetic data; not an LLM or distributed run.",
        "full_resume_exact": resumed == uninterrupted,
        "remaining_trace_exact": resumed_trace == full_trace[config["interrupt_after"]:],
        "weights_only_parameter_gap": max(abs(warm_result[key] - uninterrupted[key]) for key in ("weight", "bias")),
        "evaluation_mse": {"before": evaluate(initial_state(config), config["evaluation"]),
                           "uninterrupted": evaluate(uninterrupted, config["evaluation"]),
                           "resumed": evaluate(resumed, config["evaluation"]),
                           "weights_only": evaluate(warm_result, config["evaluation"])},
        "interrupt_after": config["interrupt_after"], "final_step": config["steps"],
    }, {"checkpoint.json": saved, "resumed.json": resumed, "weights-only.json": warm_result,
        "uninterrupted.jsonl": full_trace, "resumed.jsonl": resumed_trace, "weights-only.jsonl": warm_trace}
