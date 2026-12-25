# After the score goes up: controlled comparisons and slices

[中文](ablation-and-slices.md) · **English**

The new feed filled three more pages. The ranking team credits the model. The reranking team says it helped to keep one extra candidate. Who’s right?

Replay the same 100 requests from new readers. Each page needs 20 posts, with at most two per author. The old system passed 20 posts to the reranker. The new one kept 21 **and changed the ranking model**. These are practice numbers.

<!-- widget:feed-case -->

<div class="compact-table" markdown="1">

| Full feeds | Keep 20 | Keep 21 |
| --- | ---: | ---: |
| Old ranker | 94 | 98 |
| New ranker | 88 | 97 |

</div>

The diagonal goes from 94 to 97. There are two ways to get there:

- **Switch rankers first:** 94 → 88 → 97. Lose six full pages, then gain nine by keeping an extra candidate.
- **Keep one more first:** 94 → 98 → 97. Gain four full pages, then lose one by switching rankers.

That’s what an ablation can reveal. Within either column, switching rankers actually fills fewer pages. Keeping an extra candidate helps by nine pages with one ranker and four with the other. The five-page difference is the interaction between the two changes. You can’t see it from the diagonal alone.

Hold the candidate pool, permissions, author cap and request times fixed. Vary only the two factors in the table. Then check latency, relevance and what people actually clicked. **Three more full pages can’t explain [30 fewer clicks from new readers](../learn/mle-interview.en.md#experiment).** The replay and the online experiment don’t even have the same denominator.

## Write a falsifiable statement

<!-- path:step -->

“More information should help” is too broad. Try: “With the same candidate pool and inference budget, adding field X improves sparse-history retrieval without a meaningful regression elsewhere.”

This identifies the intervention, target population, controls, and failure condition. Define primary metrics and thresholds before inspecting results.

## Hold the comparison steady

<!-- path:step -->

| Item | Record | Risk if it changes |
| --- | --- | --- |
| Data | Version, time split, filters, deduplication | Population changes get attributed to the model |
| Candidates | Pool, sampling, positive definition | Difficulty or denominator changes make Recall incomparable |
| Compute | Training and inference budgets, seeds | Extra compute explains an apparent architecture benefit |
| Metrics | Formula, aggregation unit, slices | Identically named metrics may measure different things |
| Uncertainty | Retraining runs, resampling, intervals | A lucky run becomes a claim of repeatability |

Initially separate label changes from architecture changes. With enough budget, use a small factorial comparison to test whether they interact.

## A rising average can hide a regression

<!-- path:step -->

This example has two groups with fixed weights:

| Slice | Weight | Baseline | Candidate | Change |
| --- | --- | --- | --- | --- |
| Rich history | 80% | 0.60 | 0.66 | +0.06 |
| Sparse history | 20% | 0.50 | 0.30 | −0.20 |
| Weighted average | 100% | 0.58 | 0.588 | +0.008 |

<!-- path:result -->

The average improves while the sparse-history group regresses sharply. This does not establish a cause; it identifies something to investigate.

<!-- widget:step-weighted-slices -->

```python
weights = [0.8, 0.2]
baseline = [0.60, 0.50]
candidate = [0.66, 0.30]
change = sum(weight * (new - old)
             for weight, old, new in zip(weights, baseline, candidate))
assert abs(change - 0.008) < 1e-12
```

Between-group comparisons also require checking positive counts, candidate difficulty, and observation windows. Higher Recall in group A doesn't automatically mean better understanding of A. Matching does not eliminate every confounder. How these weights should be chosen, and how a different set of weights reverses the conclusion, are covered in [metric robustness: whose proportions the average uses](metric-robustness.en.md#population-mix).

## Measure differences, not just two means

<!-- path:step -->

For shared test samples, calculate a paired difference per unit before aggregation. If users are the unit, summarize by user. Correlated events from one user are not independent observations.

Bootstrap resampling at an appropriate independent unit can estimate test-set uncertainty. It cannot replace retraining or establish performance under a different distribution. **Sampling variation, training variation, and distribution shift are different questions.** A worked paired comparison with an exact test is in [metric robustness](metric-robustness.en.md#paired-comparison).

More slices aren't always better. Define primary slices beforehand. Patterns found after inspecting results are exploratory; check them on a fresh holdout rather than choosing the best-looking table.

## Turn the finding into a next step

<!-- path:step -->

```mermaid
flowchart TD
    A["Run both versions under a fixed protocol"] --> B["Paired differences and primary slices"]
    B --> G{"Detectable difference?"}
    G -->|No| H["Check the code path<br/>and sensitivity"]
    G -->|Yes| I["Repeat with new seeds<br/>or time windows"]
    H --> C["Inspect samples and failure types"]
    I --> C
    C --> D["Test one explanation at a time"]
    D --> E["Check an independent holdout"]
    E --> F["Controlled online validation when appropriate"]
```

With no change, check sensitivity and whether the intervention actually reached the computation. With a change, test repeatability across seeds, time, or environments. Neither result should end with only an aggregate score.

Continue: [Metric robustness](metric-robustness.en.md) · [Judge bias and validation](llm-as-a-judge/bias-and-workflow.en.md).
