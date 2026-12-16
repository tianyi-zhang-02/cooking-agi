# Minimal implementation: finish one evaluation end to end

[中文](implementation.md) · **English**

No platform or API key is needed yet. We'll process fictional judge outputs through parsing, validation, and aggregation. The goal is to prevent invalid outputs from becoming approvals and failed calls from disappearing from the denominator.

## Run it locally

From the repository root:

~~~bash
python3 07-evaluation/llm-as-a-judge/code/judge_eval.py
~~~

[Full Python implementation](code/judge_eval.py) · [Example JSONL](code/example-results.jsonl)

The standard-library-only program reads local files without networking. It reports totals, decided cases, abstentions, invalid formats, call errors, and a confusion matrix. The fixture intentionally includes a false approval, false rejection, unknown, malformed JSON, and a failed call.

Edit a judge_raw value and rerun it to see coverage and errors change. **There is no training, live judge, or measured model performance here.**

## Inputs and outputs

A record contains both the human label and raw judge output for post-hoc meta-evaluation. **Do not send the human label to the judge** in a real request.

~~~json
{
  "case_id": "toy-01",
  "group_id": "conversation-01",
  "slice": "rag_short",
  "human": "pass",
  "allowed_evidence_ids": ["policy-1"],
  "judge_raw": "{\"criterion_id\":\"policy-grounding-v1\",\"verdict\":\"pass\",\"evidence_ids\":[\"policy-1\"],\"reason\":\"Eligibility and deadline are supported.\"}"
}
~~~

Send task, candidate, criterion, and allowed evidence. Include a reference only when deliberately using reference-based evaluation. Keep human labels in a separate comparison table.

The program validates verdict values, criterion_id, field types, unknown evidence IDs, and duplicate case IDs. It cannot establish that citing policy-1 makes the reasoning correct; semantic review is still needed. Extra output fields are rejected to prevent consumers from relying on an undefined contract.

## Four states, not one score

| Status | Meaning | Treatment |
| --- | --- | --- |
| decided | Valid pass/fail | Include in conditional accuracy and confusion matrix |
| unknown | Valid output, insufficient evidence | Count abstention and route for review |
| invalid | Malformed JSON or schema | Evaluator error, not automatic candidate failure |
| error | The call did not return successfully | Infrastructure failure; retain the attempt |

Demo coverage uses **every input case** as its denominator, with failures shown separately. After adding an API, record retries individually too. Keeping only successful final attempts doesn't justify claiming 100% call success.

## Where a real model goes

~~~text
Frozen cases / evidence
→ deterministic checks
→ judge request without human labels
→ selected provider adapter
→ raw response + versions + cost + attempt
→ validation / unknown / error routing
→ join human labels by case_id
→ criterion metrics + slices + human audit
~~~

Keep the API adapter at the call step, separate from request construction and result aggregation. The rubric belongs in the scoring request; retries and statistics belong in code, not in the prompt. Use bounded retries for timeouts or rate limits and retain attempt counts and final failures. Begin with a small redacted batch and a budget limit.

Join parallel results by `case_id`, not by completion order. For caching, compare the entire grading request. Suppose a sign says “Open 10:00–18:00.” The answer “10:00” is right for “When do you open?” and wrong for “When do you close?” Only the question changed.

Hash a consistent serialization of the actual grading request. Include the task, candidate, evidence text, rubric, optional reference, template, output schema, model version and sampling settings.

```python
import hashlib
import json

def judge_cache_key(request):
    payload = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
```

For independent repeats, give each draw its own key or bypass the cache. Five reads of a cached verdict are still one judgement.

## A pre-release checklist

- Explicit rubric boundaries, hard gates, and unknown semantics.
- No case leakage across development, calibration, and holdout; no human-label leakage into requests.
- Order, length, reference conflict, injection, and missing-evidence tests.
- Human comparisons with false approvals, false rejections, coverage, and slice counts.
- Samples from pass, fail, unknown, and parser errors—not only attractive explanations.
- Parallel re-evaluation before a judge or prompt change, with traceable versions and rollback.
- A report distinguishing offline evidence from claims about online experience.

This teaching implementation is not a production framework. It lacks an API adapter, persistence, access controls, and formal uncertainty estimation. It provides a small, inspectable starting point.

<details markdown="1">
<summary>Exercise: add a nonexistent evidence ID to a sample response</summary>

The result should be `invalid` even if the verdict says `pass`. Change only the verdict to `unknown`: it is still `invalid`, because the nonexistent citation is still there.

Now clear `evidence_ids` to `[]`, keeping `unknown`, a nonempty reason, and the other valid fields. That is a valid abstention. The report should distinguish insufficient evidence from a malformed response; choosing unknown does not bypass format or citation checks.

</details>

Return: [Series overview](README.en.md) · [Calibration](calibration.en.md)
