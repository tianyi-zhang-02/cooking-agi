# Data to model: the deliverable is more than a checkpoint

[中文](data-to-model.md) · **English**

> Original teaching design, checked 2026-10-11. Continues the [document search system](README.en.md); no new trained-model results are claimed.

When a relevant document is missing, it may never have been ingested, its title may have been lost during chunking, the embedding may be unsuitable, or the evaluation may contain only easy queries. Separate these before deciding whether to repair the pipeline or train a model.

## 1 · Ingestion: retain provenance {#ingestion}

<!-- path:step -->

Documents need IDs, revisions, sources, content times, arrival times, and access scope. Images also need processing metadata such as dimensions and processor version. Behavioral events need stable event IDs, request IDs, and occurrence times. Raw content and identity retention must follow permissions, purpose, and retention limits—not a “log everything” policy.

| Situation | Required handling | Failure otherwise |
| --- | --- | --- |
| Retried event delivery | Idempotent deduplication by stable event ID | One click becomes several labels |
| Document update | Revision and replacement relationship | Search and citations reference different versions |
| Deletion or permission withdrawal | Tombstone / access event with propagation checks | Old indexes or caches keep returning removed content |
| Parsing failure | Error classification, retry, quarantine | Silent loss changes the data distribution |

A versioned table can do much of this in a small project. A message queue does not remove the need to define duplicates, ordering, late arrival, and replay. “We use Kafka” is not a data contract.

## 2 · Features: was this known at the time? {#point-in-time}

<!-- path:step -->

At 10:00 a user runs a search. To predict whether they'll click document X, the model looks up a user feature. When we replay the search later, the log contains two values for that feature. Which one should we use?

| Feature value | Event time | Available to the model | Usable at 10:00? |
| --- | --- | --- | --- |
| 2 | 09:50 | 09:51 | Yes |
| 3 | 09:58 | 10:02 | Not for another two minutes |

<!-- path:result -->

Going by event time (`event_at`) alone would give us 3. But the 09:58 event didn't reach the system until 10:02. **Replaying the 10:00 request should give us 2.** A fresh search at 10:03 would get 3.

The code counts minutes since midnight, so 10:00 is 600. For this user, keep only records where both the event time and the availability time (`available_at`) fall at or before the query. Then pick the latest of those records. A real pipeline also needs time zones, clock conventions, and late-arrival rules.

```python
def feature_as_of(records, entity, query_time):
    eligible = [
        record for record in records
        if record["entity"] == entity
        and record["event_at"] <= query_time
        and record["available_at"] <= query_time
    ]
    return max(eligible, key=lambda record: (record["event_at"], record["available_at"]), default=None)


records = [
    {"entity": "user-a", "event_at": 590, "available_at": 591, "value": 2},
    {"entity": "user-a", "event_at": 598, "available_at": 602, "value": 3},
]
assert feature_as_of(records, "user-a", 600)["value"] == 2
assert feature_as_of(records, "user-a", 603)["value"] == 3
```

What does “latest” mean here? Suppose another record arrives at 10:03 with value 9, but its event happened at 09:55. All three records are now eligible, yet `max` still picks **3** from 09:58. It compares `event_at` first and uses the later `available_at` only to break a tie.

This example assumes upstream deduplication and handles a single feature. Equal-time revisions, TTLs, and missing-value handling require additional rules. [Feast point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) illustrate historical feature retrieval, but availability time must be recorded and handled by your pipeline; a feature-store setting cannot reconstruct missing history.

## 3 · Examples: logs are not labels {#labels}

<!-- path:step -->

Back to the 10:00 search. The user sees document X at 10:00 and clicks it at 10:04. If we predict a click within five minutes of display, that click supplies the **label**. It can't go into the **features** for the 10:00 prediction.

What about the articles the user didn't click? Maybe they missed the result, disliked the title, already knew the answer, or found it irrelevant. Define negatives in terms of exposure, position, observation window, and task. An unshown candidate and an explicit rejection shouldn't silently become the same label.

| Evidence | What it offers | Remaining uncertainty |
| --- | --- | --- |
| Clicks and dwell | Responses to displayed content | Resolution of the task; position and exposure bias |
| Human relevance labels | Query–document judgments under a rubric | Agreement and coverage |
| Synthetic queries / teacher scores | Additional candidate supervision | Teacher bias, duplicates, calibration |
| Explicit irrelevant feedback | Clearer rejection | Mistakes and delayed feedback |

Separate training, development, and test by appropriate sources, times, or query families. Randomly splitting neighboring chunks of one PDF may mostly measure document memorization. Each data delivery should report deduplicated size, label balance, missingness, and source changes.

## 4 · Models: build a diagnostic baseline {#training}

<!-- path:step -->

Check keyword retrieval before adding dense retrieval; their errors may differ. Screenshot queries can use an image–text encoder such as [SigLIP](../../03-multimodal-learning/siglip.en.md), but its image vectors do not belong in an arbitrary text embedding space. Retrieve candidates through compatible channels, then fuse or rerank explicitly.

A retriever needs positive, negative, and false-negative checks. SFT for citation behavior needs chat-template, target-mask, and valid-token weighting checks. These are different supervision problems. For the retrieval side, see [dual encoders](../../04-search/dual-encoder.en.md).

If training does not fit, account for weights, optimizer, activations, and transient memory before choosing [DDP / FSDP2 / ZeRO](../../06-systems/training-frameworks.en.md). Before scaling, compare loss and one update on a fixed batch; afterward, inspect sample duplication, denominators, and accumulation. A faster implementation of the wrong objective is not progress.

## 5 · Checkpoints: recovery and deployment differ {#checkpoint}

<!-- path:step -->

| Purpose | Save or associate | Acceptance test |
| --- | --- | --- |
| Resume training | Model, optimizer, scheduler, RNG, data cursor, update count, configuration, data revision | Interrupt and compare recovered samples and updates |
| Serve inference | Weights / adapter, base model, config, tokenizer / processor, template, precision, dependencies | Fixed-input regression through the actual loader |
| Reproduce an experiment decision | Code revision, environment, splits, metric definitions, checkpoint-selection rule | Re-run the comparison |

A sharded training checkpoint may not load directly into a serving engine; an adapter also requires the correct base. Export, quantization, and merging create artifacts that need their own acceptance checks. Training-time scores do not validate the deployed artifact.

## 6 · Indexes: compatible dimensions are not enough {#index}

<!-- path:step -->

Old encoder A and new encoder B may both output 768 dimensions. That matches shape, not coordinate meaning. Encoding queries with B and searching document vectors from A may destroy the intended alignment.

Associate the model and index in a release:

```json
{
  "release": "search-demo-v2",
  "query_encoder": "encoder-b",
  "document_encoder": "encoder-b",
  "processor": "processor-b",
  "index": "index-b-snapshot-17",
  "document_snapshot": "documents-17",
  "ranking_config": "ranking-4",
  "evaluation_report": "eval-search-demo-v2"
}
```

This is a teaching manifest, not a registry's configuration format. Real identifiers should resolve to immutable revisions or content hashes. Some dual encoders intentionally use different query and document models; record the **jointly trained or validated compatible pair**, not a requirement for identical files.

Build the replacement index alongside the current one, check coverage, deletion, permissions, and retrieval quality, then switch read traffic. Roll back the compatible bundle together. Reverting only the query encoder may leave a broken combination.

## 7 · Evaluate components and the product {#evaluation}

<!-- path:step -->

Fix queries and candidate eligibility, then ask separately: was the relevant document ingested, retrieved, ranked well, and used correctly in the summary? A final answer score alone cannot locate the failing module.

| Layer | Minimum checks | Interpretation trap |
| --- | --- | --- |
| Data / index | Coverage, freshness, deletion, permissions | More coverage does not imply better relevance |
| Retrieval | Recall@k at fixed budgets, language and query slices | Increasing k is not a free improvement |
| Ranking | NDCG or suitable metrics, failure examples | Changed labels or candidate pools break direct comparisons |
| Generation | Support, citations, abstention, task completion | Valid format does not establish factual support |
| Cost | Latency, memory, encoding, training, index refresh | One forward pass is not the whole cost |

Set release gates before inspecting results and reserve the test set for final comparisons. Small samples require uncertainty and failure details, not claims of stable gains from one additional correct answer. Continue with [serving, monitoring, and feedback](serving-and-feedback.en.md).
