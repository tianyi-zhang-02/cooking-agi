# Hybrid retrieval and reranking: does another source actually help?

**English** · [中文](hybrid-and-reranking.md)

> Last reviewed: 2026-10

Back to `attention mask shape mismatch`. [BM25](tfidf-and-bm25.en.md#mask-keywords) puts A first: an old bug report that quotes the error. [The dual encoder](dual-encoder.en.md#mask-vectors) prefers B, the fix for the current version. If the reranker can read only two notes, should it get the winner from each list, or the top two from a combined list?

These are two separate decisions. **Fusion** turns the lists into one shortlist. **Reranking** reads each shortlisted note alongside the query. A note that misses the shortlist never gets that closer read.

## 1. What does each source miss?

<span id="mask-shortlist"></span>

Each source returns three notes: **A → B → C** by keyword, **B → C → D** by vector. Both find B and C; only vector search finds D, which describes the bug in different words.

| Document | Content | Keyword rank | Dense rank |
| --- | --- | --- | --- |
| A | An old-version debugging note with the exact error string | 1 | Outside top 3 |
| B | Mask broadcasting rules and a fix for the current version | 2 | 1 |
| C | A Transformer overview without this particular error | 3 | 2 |
| D | The same dimensionality issue explained with different wording | Outside top 3 | 3 |

Keyword methods such as BM25 score term matches; exact identifiers, error codes, and rare names can matter. Dense retrieval can connect different wording, but may prioritize the topic over detailed constraints. Neither source automatically captures the entire need.

Taking each list's winner gives the reranker A and B. With [reciprocal rank fusion](#rank-fusion), B and C take the two slots because both lists rank them well. D explains the same bug in different words, but the reranker never sees it. To tell whether an extra source helps, **keep the number of slots fixed** and check both what it adds and what it displaces.

## 2. Why not just add the scores? {#rank-fusion}

A BM25 score of 12.4 and a cosine similarity of 0.81 are not on the same scale. Raw addition can let the numerically larger source dominate. Normalization is an option, but its calibration still needs checking as queries change.

[Reciprocal Rank Fusion (RRF)](https://doi.org/10.1145/1571941.1572114) is a simple starting point: use ranks instead of requiring comparable raw scores.

$$
\mathrm{RRF}(d)=\sum_{r:d\in L_r}\frac{1}{k+\mathrm{rank}_r(d)}.
$$

Ranks start at 1. $L_r$ is the list actually returned by source $r$; a missing document contributes zero for that source. The constant $k$ smooths rank differences and is distinct from the final top-$K$ output size. See the formula and implementation conventions in [Elasticsearch’s RRF documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion).

Work out the RRF score for B. It ranks second in keyword search and first in dense retrieval. With $k=10$ that gives 1/12 + 1/11 ≈ 0.1742. A leads the keyword list but misses the dense list entirely, so it gets just 1/11 ≈ 0.0909.

C scores $1/13+1/12\approx0.1603$ and D scores $1/13\approx0.0769$, giving the order B, C, A, D. The $k=10$ here only makes the differences easy to see; a common default is 60, for example Elasticsearch's `rank_constant`. With 60 the order in this example is unchanged, and the scores just sit closer together.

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

## 3. What changes when a source returns fewer results?

Increasing retrieval top-k on a fixed ranked list can only increase candidate recall or leave it unchanged. Reranking every extra candidate adds work. The effect on latency depends on how much of that work runs in parallel. This k counts results per source; it is not the RRF smoothing constant.

Keep the same four documents and change only the returned lists. The constant stays at 10; no hidden full-collection ranking is used:

| Inputs | Fused result | What changed? |
| --- | --- | --- |
| Top 3 from both sources | B → C → A → D | B and C each receive two contributions |
| Keyword top 3 only | A → B → C | D cannot enter the result |
| Top 1 from both sources | A and B tie | B loses its second-place keyword contribution |

Disable dense retrieval: D has no way into the candidate set. Reduce both lists to top 1: B loses its second-place contribution. **Fusion can use only the results it receives.** A larger smoothing constant cannot recover content that was never retrieved.

RRF discards raw score gaps, so it cannot distinguish a narrow first-place win from an overwhelming one. Duplicate entries within a source must not earn repeated credit. It is a transparent baseline, not a universally optimal fusion method.

## 4. What does reranking add?

Why rerank documents you can already retrieve? The right document might rank eighth when the reader sees only the top three. Reranking can move it into view. If it never makes the candidate list, revisit retrieval first.

If A and B survive, the next question is whether either fix works in the current version. A cross-encoder can read the question alongside each passage and score the pair. An LLM judge with explicit criteria is another option, but check cost, consistency and whether instructions inside a document can sway it.

For a concrete scoring rule, consider [Qwen3-Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B). It puts the query and candidate into one prompt asking whether the candidate meets the requirement. At the last position, it takes the logits for “yes” and “no,” applies a softmax over those two tokens, and uses the probability of “yes” as the score. With logits 2 and 0, the score is $e^2/(e^2+1)\approx0.881$. This is hand arithmetic, not model output. It shows that the score comes from jointly reading the query and candidate, rather than from the dot product of two independent vectors.

```text
Documents the user may access
    ├─ Keyword results ─┐
    └─ Dense results ───┴→ Deduplicate and fuse → Fixed pool → Rerank → Evidence context
```

Enforce access controls before sending content to a model or service that is not allowed to see it. “Do not mention it in the answer” is not access control. If the index cannot filter, perform checks in a trusted retrieval layer and account for the smaller pool after filtering.

A reranker can reorder only the candidates it receives. If the correct document was never indexed or retrieved, a more expensive reranker cannot recover it. This concerns pure reranking; an agent allowed to search again is a different design with a separate budget.

## 5. Compare under the same budget

Comparing 100 dense candidates against 100 dense plus 100 keyword candidates increases both the candidate count and the downstream computation. Do not attribute the entire gain to the fusion algorithm.

| Comparison | Hold fixed | What does it test? |
| --- | --- | --- |
| Dense-only vs hybrid | Final pool size, corpus snapshot, evaluation queries | Does the added source recover unique relevant content? |
| RRF vs learned fusion | The same source results | Does the fusion rule improve ordering? |
| No reranking vs reranking | Candidate set and labels | Can reranking promote good content already present? |
| Different budgets | Record per-stage depth, latency, and cost | Is the extra computation worthwhile? |

Suppose there are three known relevant documents. One source finds $\{B\}$, the other $\{B,D\}$. Their union finds two, not three. Duplication and unique positives are useful measures, provided incomplete judgments remain explicit: unlabeled is not automatically irrelevant.

## 6. Do not fill the context with near-duplicates

The final context is another budget. Five similar explanations may be less useful than one explanation and one version-specific note. Preserve sources, dates, and passage boundaries so the answer’s evidence can be inspected.

Longer context does not guarantee more usable evidence. [Lost in the Middle](https://arxiv.org/abs/2307.03172) found sensitivity to relevant information’s position in its tested settings. That does not establish identical behavior for every model, but it is a reason to measure grounded answers rather than stopping at retrieval scores.

Continue with the [evaluation stack](../07-evaluation/evaluation-stack.en.md): separate missing evidence from evidence that was retrieved but used incorrectly before choosing the next fix.
