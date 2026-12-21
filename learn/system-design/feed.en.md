# Design 01: a feed that does more than repeat itself

[中文](feed.md) · **English**

> Original exercise · All scale and budget numbers are assumptions, not platform data.

## Define the task

Your ranker has picked the top 20 posts. Are you done? The post in 18th place is the third from the same author. If the feed allows only two posts per author, you have a page of 19.

<!-- widget:feed-case -->

The diagram uses **ranks, not post IDs**. If only rank 18 breaks the cap, ranks 19 and 20 each move up one slot. An eligible post at rank 21 fills the gap. But if all the candidates come from eight authors, even ten great posts per author can fill only $8\times2=16$ slots. You need more authors, not a longer list from the same eight.

Now put that constraint into the design. A community feed returns 20 posts from a million eligible ones, including posts from authors the reader doesn’t follow. The server has a 200 ms p95 budget. A new post should be discoverable within five minutes. Leave ads and video out of scope.

Time the request from arrival at the service to the response leaving it. Measure rendering separately. Does “five minutes” mean searchable or actually seen? Index lag tells you the former. The latter also depends on who opens the app and whether the post makes the top 20.

## Start with a small design

```mermaid
flowchart LR
 A["Request and user context"] --> B["Follow / interest / fresh candidates"]
 B --> C["Merge, deduplicate, check eligibility"]
 C --> D["Budgeted ranking"]
 D --> E["Author and topic constraints"]
 E --> F["20 results and logs"]
```

Pull candidates from followed authors, similar interests and fresh posts. Merge and deduplicate them, then remove deleted, private or blocked items. Precompute vectors and indexes offline or nearline, but check current permissions and the reader’s latest actions at request time. An interpretable first ranker makes mistakes easier to trace.

There are two cuts here. **Ranking** keeps the top K by predicted click probability, breaking ties in favor of smaller post IDs. A [min-heap](../mle-interview.en.md#top-k) uses negative IDs to evict the larger ID first on a tie. **Reranking** walks that list, skipping any author who already has two slots and looking further down for a replacement.

Log the number of eligible authors, the ranks skipped because of the cap and the number of slots filled. Ten authors are necessary but not sufficient: if nine supply two posts each and the last supplies one, you still get only 19.

## Important trade-offs

| Choice | Benefit | Cost |
| --- | --- | --- |
| Precomputed candidate vectors | Avoid re-encoding every post per request | Update lag; deletions must reach indexes and caches |
| Multiple candidate sources | Make room for niche interests and fresh content | Duplicate candidates, quotas, and timeouts |
| Diversity reranking | Avoid one author or topic dominating the feed | Possible predicted-score loss; benefits need evaluation |
| Timeout fallback | Return useful results during dependency failures | Fallbacks must still pass eligibility and block checks |

All three sources start together. Followed authors take 45 ms, interests 80 ms and fresh posts 60 ms. Waiting for all three costs 80 ms. With another 110 ms from merging to the response, this request takes **190 ms**.

Next time, interests take 120 ms. Waiting would cost 230 ms end to end. To reserve 110 ms for the rest of the work, stop retrieval at 90 ms. You could use the other sources or a cache. But with one source missing, do you still have enough authors?

These are two individual requests. Some features can only be fetched after retrieval. Trace those dependencies, then compute p95, p99 and timeout rates across requests. Adding stage averages or individual stage p95s won’t give you end-to-end p95.

## Check the design honestly

Hold candidate budget, evaluation window, and user slices fixed. Compare relevance, incremental candidates, topic coverage, duplicates, freshness, and latency. Separate new and heavy users so a large cohort cannot hide a small one.

Distinguish exposed posts, observed feedback, and unlabeled items. Not shown is not the same as disliked. Offline results inform whether to try controlled deployment; they don't substitute for online satisfaction.

Suppose new readers see more short pages. Replay the same requests and scores, changing only the shortlist from 20 to 21. Compare the fraction of full pages and the latency. A fuller page still doesn’t tell you whether anyone wanted the extra post. Next, check [when a click can enter the features](../../14-production-ml-and-recs/data-and-experiments.en.md#time).

## Challenge the design

<details><summary>Why limit repeated authors if a user likes one author?</summary><p>It isn't a universal rule. Define the product goal, then compare soft penalties, hard limits, and a user-controlled following feed. The constraint itself needs evaluation.</p></details>

<details><summary>Can a timed-out interest source fall back to cached results?</summary><p>Yes, as a candidate fallback, but permissions, deletion, and blocking still require checks. Staleness and a safety violation have different consequences.</p></details>
