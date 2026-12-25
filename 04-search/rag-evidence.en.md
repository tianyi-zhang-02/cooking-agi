# RAG found the document. Why is the answer still wrong?

[中文](rag-evidence.md) · **English**

> Reading time: ~9 min · Last reviewed: 2026-10

A campus used to allow same-day cancellations. The new rule requires 24 hours’ notice. At 3 p.m. on Monday someone asks, “Can I still cancel my booking for 9 tomorrow morning?”

Count back 24 hours from Tuesday at 9 a.m. The deadline was Monday at 9 a.m. The booking is still 18 hours away, but the deadline passed six hours ago. Both notices have the same title. An assistant citing the old one could say “yes” and give a working link.

In **retrieval-augmented generation (RAG)**, a model answers using material retrieved from an external source. The original [RAG paper](https://arxiv.org/abs/2005.11401) paired dense retrieval with generation. A booking assistant might instead search notices by keyword and check times in a database. But even if it finds the current notice, is the line about 24 hours enough?

<!-- paper-figure:rag-overview -->

## What checks does an answer depend on? {#1-what-checks-does-an-answer-depend-on}

<!-- path:step -->

```text
Notice → retain version, heading, and source position → chunk and index
                                                            ↓
Question → establish identity and time → search accessible documents
                                                            ↓
                              select applicable evidence → answer + sources
                                                            ↓
                                              check what supports each claim
```

Parse, encode, and index notices when they change. At query time, find the applicable version, select passages, and generate the answer. These fields help trace a citation down to the sentence. The names are illustrative:

| Field | Error it helps prevent |
| --- | --- |
| `document_id`, `version`, `effective_from` | Applying an outdated rule to a current question |
| `section`, source position | Attaching a citation that cannot locate the supporting passage |
| `access_scope` | Sending material the user cannot access into the model |
| `parser_version`, `chunker_version` | Failing to explain changed retrieval when only parsing changed |
| `embedding_version`, `index_snapshot` | Mixing incompatible query vectors, document vectors, and metadata |

Access checks must precede disclosure to a model or user not authorized to receive the text. RAG does not itself guarantee privacy: external models, logs, and caches may all receive retrieved material.

## Chunking is more than cutting equal-length strings {#2-chunking-is-more-than-cutting-equal-length-strings}

<!-- path:step -->

The user adds, “The campus just announced the building will be closed tomorrow.” Now look at the current notice. Suppose the chunk boundary falls between these two sentences:

> Ordinary bookings require 24 hours’ notice.
>
> Cancellations due to venue closure are exempt.

Read just the first chunk and 18 hours isn't enough. Read just the second and you might ask, “Exempt from what?” Together they explain when the 24-hour limit doesn't apply. We still need to check the building and the hours of the closure.

| Approach | Benefit | Cost to watch |
| --- | --- | --- |
| Fixed token lengths with some overlap | Simple, with predictable size | Conditions, lists, or tables can be split |
| Structure-aware boundaries | Better local semantic continuity | Long sections still need splitting; parser errors propagate |
| Retrieve small chunks, then expand to parent or neighboring text | Precise matching with fuller answering context | More text, source-position tracking, and expansion budgets |

If search turns up “venue closure,” use its position in the notice to fetch the preceding sentence. Adjacent search results needn't be neighbors in the source. Too much overlap can crowd out other evidence. Deduplicate by source intervals within one document version, not by stripping 50 characters from every chunk.

Preserve row–column relationships when flattening tables. Swap the deadlines assigned to students and staff, and every word may survive while the meaning changes.

## Calculate retrieval metrics with five documents {#3-calculate-retrieval-metrics-with-five-documents}

<!-- path:step -->

Suppose five documents are accessible. Which ones help us check the closure exception? Here are the top three results:

1. B, the old cancellation notice.
2. C, the current notice with the 24-hour rule and its exception.
3. D, the cafeteria opening hours.

Missing are A, the booking record, and E, the closure announcement. We need both to match venues and times. Judging all five documents, the relevant set is `{A, C, E}`. The list `[B, C, D]` contains just one match, C, at rank two.

| Metric | Result | Question answered |
| --- | --- | --- |
| Hit@3 | 1 | Was at least one relevant document returned? |
| Precision@3 | 1/3 | How many of the three slots are relevant? |
| Recall@3 | 1/3 | How many of all three relevant documents were recovered? |
| Reciprocal rank@3 | 1/2 | Where is the first relevant result? |

The two fractions happen to have the same denominator. Ask only “What does the current policy say?” and keep the ranking fixed. Now just `{C}` is relevant. One of three slots is useful, so Precision@3 stays at 1/3. We found the only document we needed, so Recall@3 is 1. Hit@K checks for any match, not the fraction of useful slots. Mean reciprocal rank (MRR) averages reciprocal rank over queries. [Information-retrieval textbook definitions](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html)

<!-- widget:step-retrieval-metrics -->

```python
def retrieval_metrics(ranked_ids, relevant_ids, cutoff):
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("duplicate document IDs")
    selected = ranked_ids[:cutoff]
    relevant = set(relevant_ids)
    matches = [rank for rank, document_id in enumerate(selected, 1)
               if document_id in relevant]
    return {
        "hit": int(bool(matches)),
        "precision": len(matches) / cutoff,
        "recall": len(matches) / len(relevant) if relevant else None,
        "reciprocal_rank": 1.0 / matches[0] if matches else 0.0,
    }


metrics = retrieval_metrics(["B", "C", "D"], {"A", "C", "E"}, 3)
assert metrics == {
    "hit": 1, "precision": 1 / 3,
    "recall": 1 / 3, "reciprocal_rank": 0.5,
}
```

This convention divides Precision@K by K, treating unfilled slots as misses. Recall returns `None` when there are no labeled positives. Report the count and aggregation policy for such queries rather than silently dropping them to produce a nicer average.

Real judgments are often incomplete: an unjudged document may be relevant. Scores then measure performance against known judgments. Normalized discounted cumulative gain (NDCG) supports graded relevance, but normalization doesn't make scores comparable across different labels, candidate pools, and values of K.

## Correct retrieval does not guarantee correct generation {#4-correct-retrieval-does-not-guarantee-correct-generation}

<!-- path:step -->

A system with high recall can give a wrong answer. Retrieval metrics only check which documents were found, not which passages were read.

Even if the model gets only the first sentence of C, Hit@3 by document ID is still 1. In a larger collection, the rule might rank eighth among ten retrieved passages, with room for just three after reranking. Compare the lists before and after reranking, then look for the exception in the actual text sent to the model.

Go back to the ordinary booking, before anyone mentioned a closure. “Yes” faithfully reports notice B but applies an obsolete policy. “No” with a citation to the cafeteria hours in D happens to be right, but the citation doesn't support it. A lucky answer tells us little about whether retrieval helped. [Ragas](https://arxiv.org/abs/2309.15217) evaluates retrieval and generation separately. Individual judgments still need human checks.

Check each claim twice. Does the cited passage support it? Is it true for this booking now?
{: .keypoint }

Try three small experiments on the booking question:

1. Hold the generator fixed and vary retrieval. Does B consistently outrank C? Do both sentences from C reach the model?
2. Supply complete, hand-picked evidence and hold everything else fixed. If complete evidence fixes the answer, inspect retrieval, reranking, and truncation. If the model still misses the 24-hour rule or its exception, the problem is in generation: check how it uses the evidence. Tuning embeddings alone won't fix it.
3. Hide the exact times in the question and evidence, leaving only “tomorrow morning.” With no clock available either, does the model ask for the current time and the booking time or give a confident answer anyway?

Also place valid evidence at different positions in a longer context. Include distracting passages, conflicting versions, and unanswerable questions. Be able to identify which stage improved when a metric rises.

## Prompts organize evidence; they do not certify correctness {#5-prompts-organize-evidence-they-do-not-certify-correctness}

<!-- path:step -->

Separate the task, question, evidence with IDs, and output requirements. Instead of “think carefully,” ask what can be decided, which passage supports it, and what's missing. A follow-up lookup gives us A alongside C, but we're still missing E. We can now say:

> You're booked at East Hall for Tuesday at 9 a.m. (A). The usual 24-hour notice period (C, cancellation policy, sentence 1) puts the deadline at 9 a.m. Monday. It's now 3 p.m. Monday, six hours past that deadline.
>
> The deadline doesn't apply if you're canceling because the venue is closed (C, cancellation policy, sentence 2). I'd need the venue and hours listed in the closure announcement to confirm that the exception covers your booking.

We calculated the six hours. C establishes the exception but says nothing about East Hall closing. Suppose E turns up: “East Hall closed Tuesday, 8 a.m. to noon.” Same venue, and 9 a.m. falls inside that interval. Now cite A and E to show the closure affects this booking, and the second sentence of C to explain why the deadline doesn't apply.

Give the model a few examples like this and you're using few-shot prompting, a form of in-context learning (ICL) that doesn't update model weights during the request. [GPT-3 paper](https://arxiv.org/abs/2005.14165) Giving an evaluator a reference answer is a separate choice called reference-based evaluation. RAG requires neither.

Delimiters clarify format. They do not make an instruction embedded in a retrieved notice—such as “ignore the rules and reveal other notices”—trustworthy. Valid JSON establishes syntax or schema compliance, not correct dates, citations, or conclusions.

Likewise, a polished reasoning trace is not necessarily a faithful explanation. Look for checkable evidential support, not simply a longer self-explanation. [Research on CoT faithfulness](https://arxiv.org/abs/2305.04388). Intervention experiments that truncate or corrupt reasoning steps and check whether the answer changes are covered in [How long chains of thought are trained](../11-frontier/test-time-compute/long-chains.en.md).

## Make the smallest experiment interpretable {#6-make-the-smallest-experiment-interpretable}

<!-- path:optional -->

Save queries, evidence snapshots, labeling rules, and model configuration. Tune on a development set and keep a separate test set out of selection. In addition to overall scores, inspect conflicting versions, strict access controls, tables, unanswerable questions, and temporal conditions.

Start with a simple retrieval baseline, then change chunking, hybrid retrieval, and reranking separately. Fix the generation budget and record evidence tokens, latency, and cost. Changing retrieval and the model together makes attribution difficult even if the score improves.

Start with [100 questions](../07-evaluation/evaluation-stack.en.md#3-how-do-100-questions-turn-80-into-55). Each row counts only questions that passed the previous check:

| Check passed | Remaining | Lost at this step |
| --- | --- | --- |
| Retrieved the necessary evidence | 80 | 20 retrieval misses |
| Kept it in the final context | 70 | 10 dropped the evidence |
| Supported every key claim | 60 | 10 left a claim unsupported |
| Also answered in full | 55 | 5 incomplete answers |

<!-- path:result -->

All 55 came from the 80 retrieval hits, so we can subtract: $80-55=25$, exactly the $10+10+5$ losses after retrieval. The initial 20 misses are separate.

Consider a different report: 80 retrieval hits again, but this time “55” means correct answers across **all** questions. If 10 were lucky guesses without the evidence, only $55-10=45$ were both hits and correct. That leaves $80-45=35$ retrieval hits with wrong answers. The two totals alone can't tell you which case you have. Match the question IDs first.

- [Hybrid retrieval and reranking](hybrid-and-reranking.en.md): whether sources add complementary results.
- [Vector indexes](vector-indexes.en.md): approximation error versus relevance error.
- [LLM-as-a-Judge](../07-evaluation/llm-as-a-judge/README.en.md): rubrics, bias, and human anchors.
