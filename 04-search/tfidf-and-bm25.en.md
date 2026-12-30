# TF-IDF and BM25: how keyword retrieval scores a document

[中文](tfidf-and-bm25.md) · **English**

> Reading time: about 12 minutes · Prerequisites: counts, logarithms, weighted sums · Last reviewed: 2026-10

You've left your umbrella on the subway again, so you go to the lost-and-found counter: “Black, long, plaid, with initials on it.” The clerk pulls four slips and checks them against those four words. **Which word helps most? And is the slip that matches best your umbrella?**

![Four slips checked against black, long, plaid and initials. A matches all four and is the only one that says initials, but that umbrella was already returned last month; B matches two and C matches one; D says dark, straight, checked, monogram, matches nothing, and is yours](assets/scene-lost-umbrella.en.svg)

“Initials” helps most. “Black”, “long” and “plaid” are each on two slips, but only A says “initials”, so that one word leaves a single slip. Yet A is last month's slip: the same umbrella, left on the subway that time too, and you already picked it up. This time a different clerk filled in the slip and wrote “dark, straight, checked, monogram”. That is D: the same umbrella, with not one word in common.

<span id="mask-keywords"></span>

Keyword search checks words the same way. Search for `attention mask shape mismatch`. An old bug report, A, quotes all four words. The current fix, B, explains how to broadcast a mask. Which one will BM25 put first? Strip each of four notes down to four space-separated terms:

- **A · old bug report: 3.283** — `attention mask shape mismatch`
- **B · current fix: 1.386** — `mask shape broadcast fix`
- **C · model overview: 0.693** — `attention module model overview`
- **D · another fix: 0** — `align dimensions before padding`

With the [BM25 formula below](#bm25-score), every note has average length and every matched term occurs once, so each match contributes just its IDF. Two notes mention each of `attention`, `mask` and `shape`, worth 0.693 apiece. Only A mentions `mismatch`, worth 1.204 on its own. A wins on wording, not because the fix still applies. D shares no words at all. [Try the same search with vectors](dual-encoder.en.md#mask-vectors) and watch what happens to D.

Before the formula, consider two changes. Repeating `cache` 20 times should not make a note 20 times more useful than an explanation of the error. And one mention of `error` in a one-line incident record may provide a different clue from one mention in an entire manual. BM25 accounts for diminishing returns from repetition and differences in document length. **It still does not understand which passage solves the problem.**

> The umbrella analogy covers one thing: the more words match, and the rarer they are, the higher a slip ranks. The four slips correspond to the four notes above. “Initials” corresponds to `mismatch`, which only one note contains, worth about 1.204; “black”, “long” and “plaid” correspond to `attention`, `mask` and `shape`, each in two notes and worth about 0.693. Slip A is the old bug report, and slip D is the note that says it in other words and scores 0. It leaves out two things. All four slips are the same length, so they can't show what to do when lengths differ; and each word is written once, so they can't show how much repeating a word should add. The formula below handles both.

The next four notes, about `cache error`, let us vary what we just held constant: how often a term occurs and how long each document is. To tune a search system of your own, skip to the [parameter comparison](#parameter-choice) or the [implementation](#implementation).

## Occurrences in one document versus documents containing a term {#1-occurrences-in-one-document-versus-documents-containing-a-term}

<!-- path:step -->

The query is `cache error`. To make every step checkable, use these already-tokenized documents and ignore order, punctuation, and case processing.

| Document | Tokens | Length | `cache` count | `error` count |
| --- | --- | --- | --- | --- |
| A | `cache cache error` | 3 | 2 | 1 |
| B | `cache error` | 2 | 1 | 1 |
| C | `cache guide setup notes` | 4 | 1 | 0 |
| D | `release notes` | 2 | 0 | 0 |

Term frequency (TF) counts within a document: `cache` appears twice in A. Document frequency (DF) counts documents across the collection: 3 documents contain `cache`. Its DF is 3, **not its 4 total occurrences**.

There are $N=4$ documents, with average length $\overline L=(3+2+4+2)/4=2.75$. All statistics come from the same collection snapshot. Changing the documents or chunking changes these statistics too.

## TF-IDF: give less common terms more weight {#2-tf-idf-give-less-common-terms-more-weight}

<!-- path:step -->

TF-IDF multiplies term frequency by inverse document frequency (IDF): one measures repetition within the document, the other measures rarity across the collection. Choose a simple convention with natural logarithms:

$$
\begin{aligned}
\operatorname{idf}(t)&=\ln\frac{N}{\operatorname{df}(t)},\\
w(t,d)&=f(t,d)\operatorname{idf}(t).
\end{aligned}
$$

$f(t,d)$ is the count of term $t$ in document $d$. Sum document weights for distinct query terms, once per term. An absent term contributes zero; query terms outside the collection vocabulary are ignored. TF-IDF names a family of weighting conventions, not a unique scoring function. The [IR textbook definition](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html) gives this product form.

The IDF of `cache` is $\ln(4/3)\approx0.2877$; for `error`, it is $\ln(4/2)\approx0.6931$.

<!-- path:result -->

A therefore scores $2\times0.2877+0.6931\approx1.2685$, compared with B's $0.9808$.

| Document | `cache` contribution | `error` contribution | TF-IDF sum |
| --- | --- | --- | --- |
| A | 0.5754 | 0.6931 | **1.2685** |
| B | 0.2877 | 0.6931 | 0.9808 |
| C | 0.2877 | 0 | 0.2877 |
| D | 0 | 0 | 0 |

A beats B by repeating `cache`. That is not necessarily wrong, but should 20 repetitions count 20 times as much?

One option replaces a positive frequency with $1+\ln f$, keeping absent terms at zero: [sublinear TF](https://nlp.stanford.edu/IR-book/html/htmledition/sublinear-tf-scaling-1.html). Another represents both query and document as weighted vectors and uses cosine normalization. **That is not the sum above**: if both vectors include IDF, each matching coordinate contributes an IDF-squared factor to the dot product, followed by division by vector norms. Compare formulas, not just the name “TF-IDF.”

### Does repeating a document really double its score? {#tf-conventions}

Duplicate `cache error` to get `cache error cache error`, holding IDF fixed. Raw counts change from `[1, 1]` to `[2, 2]`, doubling the weighted sum above. Relative frequencies stay at `[1/2, 1/2]`. With L2-normalized TF-IDF, the vectors also have the same direction, so their cosine scores against a fixed query are unchanged.

“TF-IDF ignores length and rewards repetition without a limit” therefore describes only particular implementations. [Scikit-learn 1.7](https://scikit-learn.org/1.7/modules/feature_extraction.html#tfidf-term-weighting) uses L2 normalization by default, with smoothed IDF $1+\ln((N+1)/(\operatorname{df}+1))$, rather than this section's raw-count sum. Holding collection statistics fixed isolates repetition; adding a document and fitting again can change IDF as well.

## BM25: repetition helps, but not proportionally forever {#bm25-score}

<!-- path:step -->

BM25 accounts for document length because a long document has more chances to mention a word in passing. If a one-line log entry and an entire manual each mention `error` once, the log entry is often the better place to start.

Use this BM25 variant with positive IDF:

$$
\begin{aligned}
r_t&=\frac{N-\operatorname{df}(t)+0.5}{\operatorname{df}(t)+0.5},\\
\operatorname{idf}_{+}(t)&=\ln(1+r_t).
\end{aligned}
$$

$$
\begin{aligned}
a_d&=1-b+bL_d/\overline L,\\
g(t,d)&=\frac{f(t,d)(k_1+1)}{f(t,d)+k_1a_d},\\
S(q,d)&=\sum_{t\in\operatorname{unique}(q)}
\operatorname{idf}_{+}(t)g(t,d).
\end{aligned}
$$

Set $k_1=1.2,b=0.75$. The IDF convention and parameter defaults can be checked against [Lucene 10.3.1](https://lucene.apache.org/core/10_3_1/core/org/apache/lucene/search/similarities/BM25Similarity.html). This is a teaching formula, not a bit-for-bit reproduction of Lucene's complete scorer, field statistics, or length encoding.

Here $r_t$ is an intermediate ratio for IDF, $a_d$ adjusts for document length, and $g(t,d)$ is the adjusted frequency factor. Sum the query-term contributions to obtain $S(q,d)$. These intermediate values make the calculation easier to inspect; they are not extra parameters to tune.

There are two separate effects:

- **Term-frequency saturation:** hold the length adjustment fixed. Each additional repetition adds less than the previous one.
- **Length normalization:** at the same term frequency, a longer document is generally discounted. One occurrence in a 10-word record and one in a long survey need not carry the same evidence.

Isolate frequency by fixing $L_d/\overline L=1$:

| Frequency $f$ | Raw TF | $f(k_1+1)/(f+k_1)$ with $k_1=1.2$ |
| --- | --- | --- |
| 1 | 1 | 1.0000 |
| 2 | 2 | 1.3750 |
| 4 | 4 | 1.6923 |
| 8 | 8 | 1.9130 |
| 10 | 10 | 1.9643 |

For a one-word query and two documents of average length, repeating the term ten times instead of once raises the BM25 term frequency factor from 1 to 22 / 11.2 ≈ 1.96. The IDF is the same, so the score less than doubles. Appending nine copies would change the document length as well, invalidating that shortcut.

With length fixed, this factor approaches $k_1+1=2.2$. Since 8.0, Lucene drops the $(k_1+1)$ factor from the numerator (LUCENE-8563): it is the same constant for every document and does not change the ranking. If term frequencies, IDFs, length normalization and all other scoring terms match, removing this factor scales the scores by $1/2.2$ without changing their order ([BM25Similarity source in 10.3.1](https://github.com/apache/lucene/blob/releases/lucene/10.3.1/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java)). Comparing actual Lucene output also requires checking the analyzer, statistics and length encoding; the constant alone does not guarantee a match. This is a controlled comparison, not a claim that appending words leaves length unchanged. Actually adding repetitions changes both frequency and length.

Back to our documents: the new IDFs are $0.3567$ for `cache` and $0.6931$ for `error`. A's length adjustment is $1-0.75+0.75\times3/2.75\approx1.0682$. First compute its frequency factor $g(\texttt{cache},A)$, then multiply by IDF:

$$
\begin{aligned}
\frac{2\times2.2}{2+1.2\times1.0682}&\approx1.3407,\\
0.3567\times1.3407&\approx0.4782.
\end{aligned}
$$

| Document | `cache` contribution | `error` contribution | BM25 sum |
| --- | --- | --- | --- |
| A | 0.4782 | 0.6683 | 1.1465 |
| B | 0.4015 | 0.7802 | **1.1817** |
| C | 0.3008 | 0 | 0.3008 |
| D | 0 | 0 | 0 |

<!-- path:result -->

B now narrowly beats A: both cover the query, B is shorter, and A's extra occurrence helps less.

**This is a formula's ranking, not a human relevance label.** One document might only repeat an error, while another explains the fix. Usefulness needs separate evidence.

<span id="4-parameters-and-conventions-worth-separating"></span>

## Parameters and conventions worth separating {#parameter-choice}

<!-- path:optional -->

| Change | Direct effect | Caveat |
| --- | --- | --- |
| $k_1=0$ | Each matched term contributes its IDF, independent of frequency | Return zero for absent terms rather than computing $0/0$ |
| Increase $k_1$ | At a fixed length ratio, allow larger differences from repetition | Larger is not automatically better; tune on development data |
| $b=0$ | Disable length normalization | Saturation remains; this is not raw TF |
| $b=1$ | The length adjustment becomes $L_d/\overline L$ | Longer documents do not always lose: counts and matched terms also matter |

Some BM25 definitions omit the outer `1 +` in IDF. Under that convention, terms appearing in more than half the documents can receive negative IDF; `cache` would here. A difference in formula is not necessarily a bug. The [IR textbook's BM25 section](https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html) discusses these forms.

BM25 scores are not relevance probabilities, and should not be blindly added to embedding cosine scores. [RRF](hybrid-and-reranking.en.md#rank-fusion) is one way to combine rankings without requiring comparable raw scores.

### A higher score or just the first item in a tie? {#tied-scores}

Consider a different collection: 6 documents, exactly 3 containing `cache`. Under the IDF convention without the outer `1 +`:

$$
\operatorname{idf}(\texttt{cache})=\ln\frac{6-3+0.5}{3+0.5}=0.
$$

For a query containing only `cache`, repetitions contribute nothing. An engine may break ties by document ID or input order, but **the first result did not earn a higher score**. Our positive-IDF convention gives $\ln 2$ instead, allowing frequency and length to affect this term's score.

[BM25Okapi in rank_bm25 0.2.2](https://github.com/dorianbrown/rank_bm25/blob/0.2.2/rank_bm25.py#L79-L113) illustrates why conventions matter: it starts without the outer `1 +`, then replaces negative IDFs; a zero IDF is not made positive by that step. Inspect per-term contributions and ties before explaining a ranking. An experiment with $b=0$ also cannot demonstrate length normalization: it has switched that factor off.

## Implement the calculation before optimizing retrieval {#implementation}

<!-- path:optional -->

A term's contribution is short. The outer `LexicalIndex` validates parameters and computes statistics; this helper assumes valid inputs and positive average length for terms that occur in the collection.

```python
def bm25_term(frequency, length, average_length, inverse_frequency, k1, length_weight):
    if frequency == 0:
        return 0.0
    length_factor = 1 - length_weight + length_weight * length / average_length
    return inverse_frequency * frequency * (k1 + 1) / (frequency + k1 * length_factor)
```

The code names the formula’s $b$ parameter `length_weight`. The complete standard-library implementation is [lexical_retrieval.py](code/lexical_retrieval.py). From the repository root, run:

```bash
python3 04-search/code/lexical_retrieval.py
```

```text
TF-IDF: [1.2685, 0.9808, 0.2877, 0.0]
BM25: [1.1465, 1.1817, 0.3008, 0.0]
```

Inputs are **sequences of already-tokenized strings**. The implementation does not tokenize or lowercase. The example's `.split()` only reproduces this English word list; it is not a Chinese search analyzer. Query terms are deduplicated. Empty documents score zero but count toward document count and average length. An empty collection returns an empty list; an all-empty collection does not divide by zero. Production engines may treat missing and empty fields differently, so check how they compute these statistics.

Building statistics visits $N$ documents containing $T$ tokens in expected $O(N+T)$ time. If a query has $M$ tokens before deduplication and $Q$ distinct terms afterward, its expected time is $O(M+N(1+Q))$, including query deduplication and producing one score per document even when the query is empty. This assumes expected constant-time hash operations. If $U$ is the total number of distinct document–term pairs, statistics storage is $O(N+U)$; the $N$ term includes empty documents. This is a transparent reference implementation, **not a large-scale search engine**.

A production query generally reads candidates from an inverted index: `cache → A:2, B:1, C:1`, `error → A:1, B:1`. D need not be scanned for these matches. Frequent terms can still have long postings lists. Top-K selection, filtering, pruning, and updates all have costs; inverted indexing does not make every query $O(1)$.

## What to check on real data {#6-what-to-check-on-real-data}

<!-- path:optional -->

| Symptom | First check | Small diagnostic |
| --- | --- | --- |
| An exact error exists but is not retrieved | Query and document analyzer compatibility | Print actual tokens for `ERR_42`, `C++`, and Chinese text |
| Scores change after chunking | Document count, DF, and average length may all change | Hold the query fixed and compare term contributions |
| Long tutorials consistently lose to short notes | Excessive length penalty or navigation boilerplate | Evaluate length slices and sweep $b$, not just the overall mean |
| Terms match, but the answer is wrong | Matching is not authority, freshness, or answerability | Inspect versions, access controls, evidence spans, then reranking / RAG |
| Paraphrasing produces no results | Too little lexical overlap | Add a dense route and compare unique relevant results at fixed total candidate count |

A rare word may be a typo, not a useful signal. Stop words, synonyms, and field weights depend on the task. Splitting or normalizing an error-code field indiscriminately can destroy its most informative part.

Keep fixed queries and relevance judgments for evaluation. Inspect exact identifiers, paraphrases, Chinese queries, and long-document slices. Select $k_1,b$ on development data and reserve held-out judgments for final comparison. The retrieval collection may include documents to be searched under the task protocol, but do not repeatedly tune parameters on test relevance labels.

## Where to go from here {#7-where-to-go-next}

- Different words with similar meaning: [dual encoders](dual-encoder.en.md).
- Combining sources: [hybrid retrieval and reranking](hybrid-and-reranking.en.md).
- Turning retrieval into a checkable answer: [RAG evidence chains](rag-evidence.en.md).
- Check your understanding: change the query to `cache cache error unknown`. This implementation should return the same scores as `cache error`. Set $b=0$ and explain the ranking change, then set $k_1=0$ and confirm that A and B tie.

These are teaching documents, not product results or model benchmarks. Beyond the formulas, check statistical and engineering conventions against your actual engine version.
