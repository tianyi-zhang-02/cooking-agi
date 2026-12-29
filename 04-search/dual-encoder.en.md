# Dual encoders: why encode queries and documents separately?

**English** · [中文](dual-encoder.md)

> Last reviewed: 2026-10

Your bike chain keeps slipping off, so you go to a bookshop to find a book on fixing it. The assistant listens, then, without looking anything up, walks you straight to the Bicycles section. On the shelf is a book called *Two-Wheel Care*; the word “chain” isn't in the title at all. **The assistant didn't open a single book. How did they know to bring you here?**

![On the left, your question on a slip, heard once: my chain keeps slipping off, how do I fix it? On the right, three bookcases: Cooking, Bicycles, Gardening. An arrow goes straight to Bicycles, where a book called Two-Wheel Care faces out; its title doesn't mention chains. Below: each book is shelved once, when it arrives. Bottom left: picking the best one still means opening it](assets/scene-bookshop-shelves.en.svg)

When the book arrived at the shop, someone looked through it and put it in the Bicycles section. That happened once; nobody has to look through it again, however many people ask. Your question only needs to be heard once too: work out which kind of question it is, and walk over. That's fast, but not every book in the section is about chains: to pick the best one, you still have to take a few down and open them.

Vector search works the same way. Search for `attention mask shape mismatch`. Note D suggests a fix: `align dimensions before padding`. Not one word matches, so [keyword search gave it a score of zero](tfidf-and-bm25.en.md#mask-keywords). How could we get D into the results?

A model might spot the connection if it read the error and the note together. But with a million passages, it would have to read a million pairs for every new question. Why keep reading the same notes?

A **dual encoder** reads the two sides separately. Encode the passages when they enter the collection. As long as the text and the way you encode it stay the same, you can reuse those vectors. Each new question needs just one encoding, followed by a search for nearby document vectors.

A vector dot product is enough background for this note. For a calculation, jump to [one training step](#training-step); if you already use a vector store, start with [model–index compatibility](#index-version). All numbers are teaching examples.

> The bookshop analogy covers one thing: each book is shelved once when it arrives and each question is heard once, so finding the right section is fast. Shelving corresponds to computing document vectors in advance, hearing the question to encoding the query, walking over to the neighbor search, and opening the book to reranking. What it leaves out: a vector is a point in a space with hundreds of dimensions, with no shelf boundaries, and “near” is measured by a dot product. Where each book goes is learned in training, not assigned by a person. And if the whole shop switched to new categories, every book would have to be reshelved; the section on why a model upgrade can break search covers exactly this.

## What does separate encoding buy? {#1-what-does-separate-encoding-buy}

<!-- path:step -->

A query encoder produces $\mathbf q=f_\theta(x)$ and a document encoder produces $\mathbf d=g_\phi(y)$. They may share parameters or use different ones. “Dual encoder” describes the computation paths, not necessarily two independently parameterized models.

$$
s(x,y)=\mathbf q^\top\mathbf d.
$$

Normalize both vectors to unit length and the dot product becomes cosine similarity. After normalization, direction determines the score; without it, magnitude matters too. This is a training–serving convention, not a harmless serving-side switch.

<span id="mask-vectors"></span>

Give the error message the unit vector $(1,0)$ and pick a unit vector for each of the four notes. Try D first: $1\times0.6+0\times0.8=0.6$. Since the second query coordinate is zero, each score is just the note's first coordinate:

- **B · current fix**: $(1,0)$ → 1.0
- **C · model overview**: $(0.8,0.6)$ → 0.8
- **D · another fix**: $(0.6,0.8)$ → 0.6
- **A · old bug report**: $(0,1)$ → 0.0

Keep three notes and D replaces the old report, A. Cut the list to two and we get B and C. The Transformer overview, C, offers no fix but beats D by $0.8-0.6=0.2$. We computed all four dot products. No index skipped D.

You can [combine this list with the keyword results](hybrid-and-reranking.en.md#mask-shortlist). All four dot products belong to the neighbor search on the second line:

```text
Document update: document → chunks → document encoder → vector index
User request: query → query encoder → neighbor search → candidates → reranking
```

We saved the cost of re-encoding the documents. Scanning $N$ vectors of dimension $d$ still takes $O(Nd)$ arithmetic. Approximate nearest-neighbor search (ANN) uses an index for faster lookup at the risk of missing some exact neighbors. Measure latency, memory, and recall rather than assuming every ANN method costs $O(\log N)$.

| Approach | What can be precomputed? | What remains per request? | Cost or limitation |
| --- | --- | --- | --- |
| Dual encoder | Document vectors | Query vector and neighbor search | Query encoding cannot inspect document details |
| Cross-encoder | Usually not the full pair score | Joint encoding of the query and each candidate | Detailed comparison is expensive; usually limited to a smaller pool |
| Late interaction | Multiple document-token vectors | Query–document token matching | More detail, but a larger index and more involved matching |

[DPR](https://arxiv.org/abs/2004.04906) is a classic learned dual encoder. [ColBERT](https://arxiv.org/abs/2004.12832) illustrates late interaction: document tokens are not all collapsed into one vector before a single dot product.

## How does similarity get learned? {#2-how-does-similarity-get-learned}

<!-- path:step -->

Mean pooling alone won't necessarily put D ahead of C. How do we teach the encoder to distinguish a working fix from a passage on the same topic? Both B and D work, so let's start with a question that has just one good answer in the batch.

Ask “Why do gradients vanish?” and take three passages, in order: repeated multiplication in an RNN, choosing a learning rate, and saving a checkpoint. The first answers the question. Call it the **positive** and compare it with the other two using a single-positive contrastive loss:

$$
\begin{aligned}
Z&=\exp(s^+/\tau)\\
&\quad+\sum_{j=1}^{B-1}\exp(s_j^-/\tau),\\
L&=-\log\frac{\exp(s^+/\tau)}{Z}.
\end{aligned}
$$

The scores are $s^+$ for the positive and $s_j^-$ for comparison $j$. The temperature is $\tau>0$. The candidate count $B$ here is $B=3$: one positive and $B-1=2$ comparisons. Only those three terms go into $Z$, not the whole collection. The larger the positive's share, the smaller the loss.

### Positive and negative examples do not imply pairwise binary classification {#infonce-and-ce}

Give all three passages a score of zero. Each exponential is 1, so the RNN passage gets $1/(1+1+1)=1/3$. Score that same passage in isolation with a sigmoid and zero gives $1/2$. Why the difference?

Single-positive InfoNCE asks which passage to pick. Counting from zero, the target is index 0. This is multiclass cross-entropy (CE) over candidate indices, not fixed topics: index 0 might refer to a different passage next time. A binary classifier asks “Is this relevant?” three separate times.

| All scores are 0 | Output | Supervision |
| --- | --- | --- |
| Candidate softmax | `[1/3, 1/3, 1/3]`, summing to 1 | Positive index `0` |
| Independent pairwise sigmoids | `[1/2, 1/2, 1/2]`, no sum-to-one constraint | Binary labels `[1, 0, 0]` |

The first loss is $-\log(1/3)=\log 3\approx1.099$. Binary cross-entropy (BCE) gives $\log 2\approx0.693$ averaged over the three pairs, or $3\log 2$ summed. A smaller number doesn't mean a better objective: the questions and reductions differ. Compare [the InfoNCE paper](https://arxiv.org/abs/1807.03748) and PyTorch 2.8's [CrossEntropyLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html) and [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html).

Add a fourth passage with a score of zero. Nothing about the original three has changed, but the softmax denominator grows from 3 to 4. The positive's share falls from $1/3$ to $1/4$. Each original pair's sigmoid stays at $1/2$.

The softmax probability depends on which other documents compete for selection. It isn't an absolute probability that a user likes the document.
{: .keypoint }

Pass temperature-scaled logits directly to `CrossEntropyLoss`. Passing probabilities as logits applies softmax a second time and changes the objective.

### Cross-entropy does not require human labels {#where-labels-come-from}

A loss receives targets and predictions. It does not know whether a person supplied the target, the text already contained it, or a pairing rule produced it.

| Task | What is the choice set? | Where does the target come from? |
| --- | --- | --- |
| Topic classification | Predefined topics | Human or other labeling processes |
| Next-token prediction | The model vocabulary | The next token in the text |
| Single-positive retrieval | This sampled candidate set | Annotations, paired data, or another supervision rule |

All three can use cross-entropy. Self-supervision still has targets; InfoNCE still needs a positive-pair rule. Sampling defines the comparison set, and CE computes the loss within it. A large vocabulary does not force a language model to use InfoNCE. Cost depends on the output layer, sampling, and implementation, not just the loss's name. See [cross-entropy step by step](../00-foundations/pytorch/cross-entropy.en.md).

## Work through one training step {#training-step}

<!-- path:step -->

Go back to the three passages. The code puts the positive at index 0, so $[s^+,s_1^-,s_2^-]$ lists the scores for the RNN, learning rate, and checkpoint passages, in that order. Use $[2,1,0]$ at temperature 1. These are general scores, not dot products constrained to unit vectors as in the opening example.

<!-- path:result -->

The denominator is $Z=e^2+e+1\approx11.107$. The RNN passage gets $p_0=e^2/Z\approx0.665$, and the full softmax gives approximately $[0.665,0.245,0.090]$. The positive already ranks first, but the loss is still $-\log p_0\approx0.408$.

Which way will the scores move? Write $z_j=s_j/\tau$ for a scaled score and $p_j$ for its probability. Subtract the target from each probability. The $+$ denotes the positive index, 0 here:

$$
\frac{\partial L}{\partial z_j}=p_j-\mathbb 1[j=+].
$$

Subtract 1 from the first probability and 0 from the others. The gradients are approximately $[-0.335,0.245,0.090]$. A descent step on independent scores would raise the RNN score and lower the learning-rate score more than the checkpoint score. An encoder shares parameters across scores, so one update need not move each score that way. Gradients with respect to the original scores $s_j$ include another factor of $1/\tau$.

<!-- widget:step-contrastive -->

```python
import math

def contrastive_step(scores, temperature=1.0):
    if not scores or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Need scores and a finite positive temperature")
    scaled = [score / temperature for score in scores]
    if not all(math.isfinite(value) for value in scaled):
        raise ValueError("Scaled scores must be finite")
    maximum = max(scaled)
    shifted = [value - maximum for value in scaled]
    weights = [math.exp(value) for value in shifted]
    total = sum(weights)
    probabilities = [weight / total for weight in weights]
    loss = math.log(total) - shifted[0]
    gradients = [(probability - int(index == 0)) / temperature
                 for index, probability in enumerate(probabilities)]
    return loss, probabilities, gradients

loss, probabilities, gradients = contrastive_step([2, 1, 0])
assert abs(loss - 0.407606) < 1e-5
assert gradients[0] < 0 < gradients[1]
assert abs(sum(gradients)) < 1e-12
assert math.isclose(contrastive_step([1e20, 1e20])[0], math.log(2))
```

The last check deliberately assigns two candidates the same enormous score. Each receives half the probability, so the loss must be $\log 2$, not zero. Subtract the maximum and compute the loss directly from the shifted scores. Adding the large number back and subtracting it again can erase a small loss through floating-point rounding.

Replace the second passage with another good explanation of vanishing gradients. Leave its score at 1 and its label unchanged. The code still returns $+0.245$, calling for a lower score on a good answer. That's a **false negative**.

### Is bringing positives together enough? {#contrastive-geometry}

Encode every query and document as the same vector, and positive pairs are certainly close. Unfortunately, everything else is just as close: retrieval cannot distinguish candidates. Keep one positive, two comparisons, unit vectors, and temperature 1:

<figure class="worked-update" lang="en" id="geometry-example">
<figcaption>The positive stays in place; move only the comparison documents</figcaption>
<ol>
<li><strong>Everything at one point</strong><span>Query, positive, and both comparisons are (1, 0). Scores are [1, 1, 1], giving the positive probability 1/3.</span></li>
<li><strong>Separate the comparisons</strong><span>Keep query and positive at (1, 0). Move the comparisons to (0, 1) and (−1, 0). Scores become [1, 0, −1].</span></li>
<li><strong>Compare the losses</strong><span>The loss falls from about 1.099 to 0.408. This illustrates candidate discrimination, not measured retrieval quality.</span></li>
</ol>
</figure>

Why does 0.408 turn up again? Subtract 1 from each entry of $[2,1,0]$ and you get $[1,0,-1]$. The numerator and denominator both pick up a factor of $e^{-1}$, leaving the probabilities unchanged.

Ask two questions about the geometry. How close are positive pairs (alignment)? How evenly do the vectors spread out rather than crowding into one region (uniformity)? Moving two comparisons does not prove that a uniform layout solves retrieval. Documents could be evenly spaced around a circle while every query points to the wrong one.

<details markdown="1">
<summary>What assumptions sit behind the uniformity result?</summary>

[Wang and Isola (ICML 2020), §4](https://proceedings.mlr.press/v119/wang20k/wang20k.pdf) study unit-sphere representations under specified positive-pair and negative-sampling distributions. Their main decomposition takes an infinite-negative limit at fixed temperature; it does not guarantee uniform embeddings after finite-batch training. Perfect alignment and uniformity may not be jointly realizable.

Positive-pair distances and representation concentration can help with diagnosis. They do not replace task evaluation when positive definitions or negative sampling are biased. Nor does uniformity require every semantic topic to contain the same number of documents.

</details>

## Multiple positives and hard negatives {#4-multiple-positives-and-hard-negatives}

<!-- path:optional -->

Back to the mask error. Suppose only B is labeled as a fix, and D is the positive for another query in the batch. Reusing D as an **in-batch negative** costs almost no extra encoding work. The trouble is that D fixes our problem too.

Train on just the top three notes, B, C, D, with their original scores $[1,0.8,0.6]$ at temperature 1. D gets $e^{0.6}/(e^1+e^{0.8}+e^{0.6})\approx0.269$ of the probability. If only B counts, D's gradient is $0.269-0$. The objective pushes down on both C and D. Check for duplicates and multiple positives, especially in larger batches where false negatives may be more common.

A random document, another user's positive interaction, or an unexposed item is not automatically confirmed irrelevant to this query. Such items can be training comparisons, but state that assumption. An absent positive label is not evidence that the user rejected the item.

For a known positive set $P$, one design maximizes its total probability:

$$
L_{\mathrm{set}}=-\log\sum_{j\in P}p_j.
$$

Take $P=\{B,D\}$. As long as the probabilities of B and D add up to the same total, this loss doesn't change, even if B gets nearly all of it. That may suit a search where either fix will do.

If we want both fixes to be easy to find, we can average their individual losses instead: $L_{\mathrm{avg}}=-|P|^{-1}\sum_{j\in P}\log p_j$. This gives B and D half the target probability each. With the same scores, D's gradient is now $0.269-0.5=-0.231$. The objective now favors lowering C's score and raising D's.

Harder negatives are not always better. A high-scoring “negative” might expose a model error or a missing label. Inspect a small set before increasing difficulty. Record where negatives came from, when they were mined, and which model found them; see [feedback and objectives](../01-data-and-feedback/feedback-to-objectives.en.md).

Evaluation also needs a fixed candidate pool and labeling protocol. Adding negatives or changing the sampling method changes task difficulty; the resulting loss or Recall change cannot be attributed entirely to model quality.

## Why can a model upgrade break search? {#index-version}

<!-- path:optional -->

Suppose training updates both encoders, but deployment updates only the query encoder while retaining old document vectors. Dimensions and APIs still match, but the two spaces may no longer align. Unless compatibility with the old space was explicitly enforced, “both are 768-dimensional” is not enough. A two-dimensional rotation example, and the version information to store beside an index, are in [why a model swap needs a new index](embedding-models.en.md#index-swap).

Replay known queries and check the model versions, templates and normalization on both sides. If documents need re-encoding, deploy the new query model and its rebuilt index together and keep the previous pair for rollback. Then run exact and approximate search over the same documents:

1. **Exact search also misses the document:** inspect representation, training data, chunking, and ingestion.
2. **Exact search finds it but ANN does not:** inspect indexing parameters, quantization, filters, and search budget.

The ANN recall in step 2 only measures how well approximate search recovers exact neighbors; it is not relevant-document Recall. The difference is covered in [vector indexes](vector-indexes.en.md#ann-vs-task-recall).

## Before adding more vectors {#6-before-adding-more-vectors}

<!-- path:optional -->

A query asking for both beginner-friendly explanation and mathematical detail may lose one constraint in a single vector. Try keyword support, query reformulation, or reranking a small pool before adding more vectors. The evidence for multi-vector retrieval is useful content missed by the single-vector baseline, not simply a larger query budget.

Hold the final reranking pool size fixed and track unique relevant additions, duplication, latency, and index size. For checkpoint selection, read [Qwen3 Embedding and BGE-M3](embedding-models.en.md); for combining retrieval paths, continue to [hybrid retrieval and reranking](hybrid-and-reranking.en.md).
