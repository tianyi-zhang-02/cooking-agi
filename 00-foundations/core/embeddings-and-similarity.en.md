# Why vectors can represent meaning

[中文](embeddings-and-similarity.md) · **English**

> Reading time: about 6 minutes · Last reviewed: 2026-10

Search for “how to store an apple” and you probably want tips on keeping fruit fresh. Search for “how to free up storage on an Apple phone” and you'd expect a different result.

Suppose the tokenizer maps both spellings of “apple” to the same token. Both lookups return exactly the same vector. Where does the difference come from?

## Start with a lookup, but do not stop there

<!-- path:step -->

With $V$ tokens and $d$ numbers per token, an embedding table is $E\in\mathbb{R}^{V\times d}$. If “apple” has ID 7, both queries select the row at index 7. **An ID is an address, not a distance**; IDs 7 and 8 need not be more similar than 7 and 100.

The lookup can't see the surrounding words. The Transformer can use them to build a different hidden state at each position. In a bidirectional encoder, for instance, “apple” can pick up on “phone” to its right. For retrieval we often want one vector for the **whole query**, so we pool the hidden states and project the result:

```mermaid
flowchart TD
    A["Token ID"] --> B["Input embedding lookup"]
    B --> C["Transformer: use context"]
    C --> D["Hidden state at each position"]
    D --> E["LM head: next-token prediction"]
    D --> F["Pooling + projection: retrieval vector"]
```

Should we take the last non-padding token, average the states, or read a special token? That depends on how the model was trained and which pairs it learned to bring together. Averaging a language model's hidden states may give you a vector without giving you useful search results.

## What a dot product compares

<!-- path:step -->

Say the query is $q=(1,0)$ and the two articles have vectors $a=(2,2)$ and $b=(1,0)$. These are made-up coordinates. Since $b$ matches the query exactly, shouldn't it come first?

<!-- widget:sketch-direction -->

With $q$ pointing along the horizontal axis, the dot product is just the candidate's horizontal coordinate. Even at an angle, $a$ reaches two units across. For cosine similarity, scale both candidates to unit length first, then read off the same coordinate:

| Scoring rule | Score for $a$ | Score for $b$ | Winner |
| --- | --- | --- | --- |
| Dot product $q^\top x$ | 2 | 1 | $a$ |
| Cosine similarity | $1/\sqrt{2}\approx0.707$ | 1 | $b$ |

Neither calculation is wrong. Dot product depends on direction and length; cosine removes length:

$$\operatorname{cos}(q,x)=\frac{q^\top x}{\lVert q\rVert_2\lVert x\rVert_2}.$$

For unit-length vectors, dot product equals cosine. A zero vector has no well-defined direction; numerical handling must be explicit rather than dividing by zero.

Try scaling $a$ up to $(2\times10^{200},2\times10^{200})$. Squaring even one component overflows float64. At the other extreme, squaring a component of order $10^{-200}$ can round to zero.

The [example code](../code/multimodal_math.py) first divides each nonzero vector by its own largest absolute component. Our huge $a$ becomes $(1,1)$. Its direction hasn't changed, so the cosine is still $1/\sqrt2$. This avoids both overflow and mistaking a tiny vector for a zero vector. A true zero vector still raises an error.

**Should everything be normalized?** Not necessarily. Magnitude may carry information learned for a task. Match the retrieval score to the training score before choosing a metric on intuition alone.

## Similarity is not probability

<!-- path:step -->

A cosine of 0.8 does not mean an 80% probability of relevance. Softmax can distribute probability over a chosen candidate set:

$$p_j=\frac{\exp(s_j/\tau)}{\sum_k\exp(s_k/\tau)},\qquad \tau>0.$$

<!-- path:result -->

Use the dot products 2 and 1 with $\tau=1$. Candidate $a$ gets $e^2/(e^2+e)\approx73.1\%$. Add one more article with a score of 1. Nothing about $a$ has changed, but its share drops to $e^2/(e^2+2e)\approx57.6\%$.

That's a probability of choosing an item **among these candidates**, not a calibrated probability of relevance. With the same candidates and scores, lowering the temperature gives the leader a larger share without changing the ranking.

Subtract the largest logit before exponentiating to avoid overflow without changing softmax. Try the temperature control in the [CLIP experiment](../../03-multimodal-learning/clip.en.md): the ranking stays fixed while probabilities and loss change.

## How the space learns what “close” means

<!-- path:step -->

Suppose training pairs an image with one caption among several candidates. A contrastive objective increases the paired caption's relative probability. Gradients update the encoders to produce vectors that help with this objective. [InfoNCE](https://arxiv.org/abs/1807.03748) is a classic contrastive formulation.

“Semantic similarity” is not the only possible target: describing the same object, answering the same question, and appealing to the same person are different relationships. Different data and objectives can induce different useful distances. The gap between CLIP, trained on image–text pairs, and self-supervised DINO on pixel-level tasks is one example (see [vision foundation models](../../13-embodied/perception/foundation-models.en.md)); whether a direction in the vector can be read as a concept is covered in [features and superposition](../../11-frontier/interpretability/features-and-superposition.en.md).

## Check it yourself

The accompanying [pure-Python lab](../code/multimodal_math.py) computes dot products, cosine, softmax, and a symmetric contrastive loss without downloading a model:

```bash
python 00-foundations/code/multimodal_math.py
```

Predict, then edit the numbers in the script to check: if $a$ changes from `[2, 2]` to `[20, 20]`, what happens to the dot product and cosine? If you add 100 to every entry of `SCORES[0]`, what happens to the printed probabilities?

Continue with [CLIP](../../03-multimodal-learning/clip.en.md): two encoders learn to match images and text in a shared space, rather than starting with one mixed input sequence.
