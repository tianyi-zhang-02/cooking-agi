# Hybrid retrieval and reranking: does another source actually help?

**English** · [中文](hybrid-and-reranking.md)

> Last reviewed: 2026-10

You want a good dinner out this weekend and ask two friends for three places each. One says A, B, C; the other says B, C, D. C is a chain with a branch on every main street. D is a small place down an alley that only the second friend thought of, and listed last. You only have time to look at the menus of two places before deciding where to eat. **Which two do you check?**

![Two handwritten lists: one friend wrote A, B, C; the other wrote B, C, D, where C is a chain and D a small place down an alley. On the right, two ways to choose: each friend's first pick gives A and B; merging the lists by rank gives B and C. Neither way picks D](assets/scene-two-lists.en.svg)

Take each friend's first pick and you check A and B. Merge the two lists, adding points by rank, and you check B and C: C sits fairly high on both lists, so its points add up. Neither way includes D. However carefully you read the menus, you can only choose between the two you checked, and D never gets a look, however good its food.

Search works the same way. Back to `attention mask shape mismatch`. [BM25](tfidf-and-bm25.en.md#mask-keywords) puts A first: an old bug report that quotes the error. [The dual encoder](dual-encoder.en.md#mask-vectors) prefers B, the fix for the current version. If the reranker can read only two notes, should it get the winner from each list, or the top two from a combined list?

Before choosing, look for D. It offers another fix, and vector search has already found it. Yet neither approach gets D in front of the reranker. Where does it drop out?

> The two-friends analogy covers only merging lists: the two friends are the two retrievers, three places each is each returning its top three, reading the menus is reranking, and A to D are the notes below. What it leaves out is how the lists are merged: reciprocal rank fusion (RRF), below, looks only at ranks, not scores, and that is exactly how C gets into the top two.

## What does each source miss? {#1-what-does-each-source-miss}

<!-- path:step -->

<span id="mask-shortlist"></span>

Each source returns three notes: **A → B → C** by keyword, **B → C → D** by vector. Six slots, but only four distinct notes:

| Document | Content | Keyword rank | Dense rank |
| --- | --- | --- | --- |
| A | An old-version debugging note with the exact error string | 1 | Outside top 3 |
| B | Mask broadcasting rules and a fix for the current version | 2 | 1 |
| C | A Transformer overview without this particular error | 3 | 2 |
| D | The same dimensionality issue explained with different wording | Outside top 3 | 3 |

BM25 rewards A for quoting the error. That can be exactly what you want for an error code, a rare name, or a function identifier. Only dense retrieval finds D's paraphrase. But it also puts C, a general Transformer overview, ahead of D.

Take each list's winner and you get A and B. No surprise that third-place D misses out. Now combine the lists into one ranking, a step called **fusion**. With [reciprocal rank fusion](#rank-fusion), the two slots go to B and C. How does an overview with no fix beat both the exact error message and a working solution?

## Why not just add the scores? {#rank-fusion}

<!-- path:step -->

A BM25 score of 12.4 and a cosine similarity of 0.81 are not on the same scale. Raw addition can let the numerically larger source dominate. Normalization is an option, but its calibration still needs checking as queries change.

[Reciprocal Rank Fusion (RRF)](https://doi.org/10.1145/1571941.1572114) is a simple starting point: use ranks instead of requiring comparable raw scores.

$$
\mathrm{RRF}(d)=\sum_{r:d\in L_r}\frac{1}{k+\mathrm{rank}_r(d)}.
$$

Ranks start at 1. $L_r$ is the list actually returned by source $r$; a missing document contributes zero for that source. The constant $k$ smooths rank differences and is distinct from the final top-$K$ output size. See the formula and implementation conventions in [Elasticsearch’s RRF documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion).

Set $k=10$. B earns $1/(10+2)$ for second place in keyword search and another $1/(10+1)$ for first place in dense retrieval. Do the same for all four notes and sort by the sum:

<div class="compact-table" markdown="1">

| Note | Keyword | Dense | RRF score (approx.) |
| --- | --- | --- | --- |
| B | 1/12 | 1/11 | 0.1742 |
| C | 1/13 | 1/12 | 0.1603 |
| A | 1/11 | 0 | 0.0909 |
| D | 0 | 1/13 | 0.0769 |

</div>

C tops neither list, but its two contributions add up to more than A or D earns from one list. We picked 10 for easy arithmetic. With Elasticsearch's default `rank_constant` of 60, the scores come closer together but the order stays B, C, A, D.

<!-- widget:step-rrf -->

```python
def reciprocal_rank_fusion(rankings, constant=10):
    if constant < 0:
        raise ValueError("The constant must be non-negative")
    scores = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError("Deduplicate each source before fusion")
        for position, document in enumerate(ranking, start=1):
            scores[document] = scores.get(document, 0) + 1 / (constant + position)
    return sorted(scores, key=lambda document: (-scores[document], document))

assert reciprocal_rank_fusion([["A", "B", "C"], ["B", "C", "D"]]) == ["B", "C", "A", "D"]
```

The code breaks ties by document ID for reproducibility. A real system should specify its own tie convention.

## What changes when a source returns fewer results? {#3-what-changes-when-a-source-returns-fewer-results}

<!-- path:step -->

Change only how many results each source returns. Keep the RRF constant at 10 and the reranker budget at two notes. Ranks outside the returned lists earn nothing.

| Inputs | Fused result | Sent to reranker |
| --- | --- | --- |
| Top 3 from both sources | B → C → A → D | B, C |
| Keyword top 3 only | A → B → C | A, B |
| Top 1 from both sources | A and B tie | A, B |

In the last row, B loses its $1/12$ from keyword search and ties A at $1/11$. Now compare the first two rows. With keyword search alone, nobody returns D. No smoothing constant can help. With both sources, D gets as far as fourth place. Even a third slot wouldn't be enough.

If B and D are the useful notes, adding dense retrieval raises recall in the union from $1/2$ to $2/2$. At the reranker's input, A and B become B and C. Recall stays at $1/2$.
{: .keypoint }

Taking more results from a fixed ranking can't lower recall. Fusing longer lists, though, can change who makes the top two. Reranking every extra result adds work. How much longer it takes depends on parallelism.

RRF discards raw score gaps, so it cannot distinguish a narrow first-place win from an overwhelming one. Duplicate entries within a source must not earn repeated credit. It is a transparent baseline, not a universally optimal fusion method.

## What does reranking add? {#4-what-does-reranking-add}

<!-- path:step -->

Try taking one winner from each list. Our tie-break puts A ahead of B. If the answer can draw on just one note, we'd rather have the current fix, B, than the old report, A. **Reranking** gives each shortlisted note a fresh score against the question.

Specify which version matters. A cross-encoder can now read the query with A, then with B. Does A's advice still work? Do B's broadcasting rules apply? An LLM judge with explicit criteria is another option, but check cost, consistency, and whether instructions inside a document can sway it.

[Qwen3-Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) puts the query and one candidate into a prompt asking whether the candidate meets the requirement. It applies softmax to just the logits for `yes` and `no` at the last position.

<!-- path:result -->

Suppose B gives us $[2,0]$. Its score is $e^2/(e^2+1)\approx0.881$. In a separate pass, suppose A gives us $[0,0]$, for a score of $1/(1+1)=0.5$. B moves ahead of A.

These logits are illustrative. The 0.881 comes from reading the query and B together, not from a dot product of independent vectors. The two alternatives in the denominator are `yes` and `no`, not A and B. The notes' scores needn't add up to 1.

```text
Documents the user may access
    ├─ Keyword results ─┐
    └─ Dense results ───┴→ Deduplicate and fuse → Fixed pool → Rerank → Evidence context
```

Enforce access controls before sending content to a model or service that is not allowed to see it. “Do not mention it in the answer” is not access control. If the index cannot filter, perform checks in a trusted retrieval layer and account for the smaller pool after filtering.

Even a document in eighth place can move into the three passages the reader sees, provided the reranker gets it. But a reranker can reorder only the candidates it receives; it cannot recover a document that never reached it. So if only D would solve the problem, perfect scores for A and B won't help. Check whether D was indexed, which source returned it, and where the fused list was cut. An agent could search again, but count that query's time and cost separately.

## Compare under the same budget {#5-compare-under-the-same-budget}

<!-- path:step -->

Add 100 keyword results to 100 dense results and you might have anywhere from 100 to 200 distinct candidates. Rerank them all and a gain may simply reflect reading more documents. Fix the number sent to the reranker and account separately for the time and cost of the extra search.

| Comparison | Hold fixed | What does it test? |
| --- | --- | --- |
| Dense-only vs hybrid | Final pool size, corpus snapshot, evaluation queries | Does the added source recover unique relevant content? |
| RRF vs learned fusion | The same source results | Does the fusion rule improve ordering? |
| No reranking vs reranking | Candidate set and labels | Can reranking promote good content already present? |
| Different budgets | Record per-stage depth, latency, and cost | Is the extra computation worthwhile? |

Now expand the collection to include a third known relevant note that neither source finds. One source finds $\{B\}$, the other $\{B,D\}$. Count B once: recall in the union is $2/3$, not $3/3$. Track duplicates and relevant results unique to each source, but report gaps in the labels too. An unjudged note may still be relevant.

## Do not fill the context with near-duplicates {#6-do-not-fill-the-context-with-near-duplicates}

<!-- path:optional -->

B now ranks first. To answer “Will this fix work in my version?” we still need the line saying which versions use that broadcasting rule. One set of steps and one version note may be worth more than five near-identical fixes. Keep sources, dates, and passage boundaries so each claim can be checked.

Longer context does not guarantee more usable evidence. [Lost in the Middle](https://arxiv.org/abs/2307.03172) found sensitivity to relevant information’s position in its tested settings. That does not establish identical behavior for every model, but it is a reason to measure grounded answers rather than stopping at retrieval scores.

See how citing the wrong version can reverse an answer in [two booking notices with the same title](rag-evidence.en.md). To isolate where a failure occurred, see the [evaluation stack](../07-evaluation/evaluation-stack.en.md).
