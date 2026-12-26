# System design: one problem, several defensible answers

[中文](README.md) · **English**

The goal isn't to memorize a diagram. Start with explicit constraints, build a workable version, then change a condition and see where the design breaks.

These are **original teaching exercises**, not company interview questions or production configurations.

## Choose an exercise

| Exercise | Main skill | Easy mistake |
| --- | --- | --- |
| [Recommendation feed](feed.en.md) | Retrieval, ranking, freshness, and fallbacks | Ranking cannot recover an item retrieval missed |
| [Knowledge-base answers with citations](rag.en.md) | Indexing, retrieval, permissions, and evidence | Seeing a document doesn't make an answer supported |
| [Editable long-term memory](memory.en.md) | Writes, conflicts, retrieval, and deletion | Superseded information can still be retrieved |
| [Retrieval, fine-tuning or RL](choose-the-fix.en.md) | Telling a missing fact, behaviour or outcome apart, then picking the fix | A fact that changes, trained into the weights, goes stale at the next change |

## How to practice

Spend five minutes writing goals, non-goals, and constraints. Draw the data flow and label what passes between steps. Then check how the design handles a timeout, stale information, a distribution shift, or a revoked permission.

More components don't necessarily mean a better design. Removing one while preserving the important properties often shows deeper understanding.

## Design exercises versus implementation studies

Design exercises start from requirements and let you state assumptions and compare alternatives. Implementation studies start from existing code: what does it actually do, and what remains unknown? Original teaching projects are labeled separately; a design we propose is not evidence of a company's production architecture.

The [system-design reading guide](reading.en.md) keeps the resource list. Return to [Foundations](../README.en.md) for the concepts.
