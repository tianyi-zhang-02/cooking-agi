# Multi-head attention

[中文](multi-head-attention.md) · **English**

The customer has typed “two iced.” Maybe the next word is “lattes.” Maybe it’s “coffees.” What can the model use to make that guess?

## At “iced,” keep “lattes” out of sight {#coffee-order}

<!-- path:step -->

Take the split from [the tokenizer example](tokenization.en.md): `two | iced | lattes`. Training gives the model the whole order, but at “iced” it has to hide “lattes.” **Two attention heads can read the same two positions and give them different weights.**

<figure class="head-split">
  <div><b>Head A</b><span>two 75%</span><span>iced 25%</span></div>
  <div><b>Head B</b><span>two 25%</span><span>iced 75%</span></div>
  <figcaption>Each row adds up to 100%. Neither head gives any weight to the hidden word “lattes.”</figcaption>
</figure>

Remember the two rows we looked up? We got `[1, 0]` for “two” and `[0, 1]` for “iced.” Turn each row into one number: multiply the first entry by 2 and the second by 4, then add. For “two” we get `1 × 2 + 0 × 4 = 2`. For “iced” we get `0 × 2 + 1 × 4 = 4`. These are the **values** the heads will mix.

<!-- path:result -->

Using the weights in the diagram, head A gets `0.75 × 2 + 0.25 × 4 = 2.5`.

<!-- path:turn -->

**Will head B land closer to 2 or to 4?**

<details markdown="1">
<summary>Check both heads. What does that 75% mean?</summary>

Head B gets `0.25 × 2 + 0.75 × 4 = 3.5`, closer to 4. Put the results side by side to get `[2.5, 3.5]`. The network can now use both.

We used the vectors we looked up, not the IDs 12 and 7. Both heads used the same multipliers here so we could see the effect of changing just the percentages. In a trained model, each head can learn its own multipliers and produce different values.

The 75% tells you how much weight one head gave one position. To get the probability of “lattes,” the model still has to score the whole vocabulary at the output.

</details>

<!-- widget:coffee-receipt -->

Can you explain why “lattes” gets zero attention even though it’s the word we want to predict? [Next, score that prediction.](../deep-dives/training-step.en.md) Or stay here to work out where the 75% comes from. We’ll use two numbers per token instead of one.

Take three tokens again: “Cats / love / naps.” Just like “iced,” “love” is in the second position. The causal mask hides the third. Keep the same proportions:

<figure class="head-split">
  <div><b>Head A</b><span>Cats 75%</span><span>love 25%</span></div>
  <div><b>Head B</b><span>Cats 25%</span><span>love 75%</span></div>
  <figcaption>Neither head can see “naps,” so both give it zero weight.</figcaption>
</figure>

## Reading the row for “love” {#the-core-computation-match-and-aggregate-information}

<!-- path:step -->

Start with head A. Suppose the value vectors are `[2, 0]` for “Cats” and `[0, 4]` for “love.” Weight each vector by its share of the bar:

<!-- path:result -->

<p class="value-mix"><span>0.75 × [2, 0]</span> + <span>0.25 × [0, 4]</span> <span>= [1.5, 1]</span></p>

The 1.5 comes entirely from “Cats.” The 1 comes entirely from “love.” To isolate the effect of the weights, we give head B the same value vectors. It flips the proportions and gets `[0.5, 3]`.

That 75% tells us **how much weight head A gives “Cats.”** It says nothing directly about the probability of predicting “naps.” Where does the split come from?

## From three scores to two head outputs {#what-the-attention-matrix-represents}

<!-- path:step -->

In self-attention, three learned linear projections turn the same input $X$ into $Q$, $K$, and $V$:

$$
\begin{gathered}
Q=XW_Q\\
K=XW_K\\
V=XW_V
\end{gathered}
$$

Take the **query** at “love” and compare it with the **key** at each position. Those comparisons determine the proportions. What actually goes into the mixture? The **values** in the last column.

For head A, use $q_2=(\sqrt 2,0)$. The subscript 2 is the position of “love.” We chose these numbers to make the arithmetic easy: taking the exponential of $\ln 3$ gives exactly 3.

<div class="compact-table" markdown="1">

| $j$ | $k_j$ | $v_j$ |
| --- | --- | --- |
| 1 · Cats | $(\ln 3,0)$ | `[2, 0]` |
| 2 · love | $(0,\ln 3)$ | `[0, 4]` |
| 3 · naps | $(\ln 4,\ln 4)$ | `[4, 4]` |

</div>

<details markdown="1">
<summary>How big are these matrices? What changes in cross-attention?</summary>

$Q,K,V$ are matrices, not three coordinates. For a sequence of $T$ tokens, each head has $Q$ and $K$ of shape $(T,d_k)$. The widths must match for the dot product. The shape of $V$ is $(T,d_v)$. We chose $d_v=d_k=2$, but the two widths need not match.

In cross-attention, the keys and values can come from a different sequence. You still get one row of scores per query, but the other sequence determines the number of columns. See [the original Transformer](vanilla-transformer.en.md).

</details>

### 1. Score each word from “love” {#1-compute-one-scalar-score-for-every-pair-of-tokens}

The second coordinate of $q_2$ is zero. Only the first coordinate of each key contributes to the dot product. Dividing by $\sqrt{d_k}=\sqrt 2$ gives us three scores:

$$
\begin{aligned}
s_{21}&=(\sqrt 2\cdot\ln 3+0)/\sqrt 2=\ln 3,\\
s_{22}&=(0+0)/\sqrt 2=0,\\
s_{23}&=(\sqrt 2\cdot\ln 4+0)/\sqrt 2=\ln 4.
\end{aligned}
$$

Doing the same for the other two queries fills in a $3\times3$ table. One matrix product computes all three rows:

$$
S=\frac{QK^\top}{\sqrt{d_k}},\qquad
S_{ij}=\frac{\mathbf q_i^\top\mathbf k_j}{\sqrt{d_k}}
$$

In this $T\times T$ score matrix, row $i$ is the position doing the reading and column $j$ is the position it might read. So $s_{23}$ is the score “love” gives “naps.” It's the highest score in the row. We haven't touched $V$ yet.

### 2. The answer got the highest score. Now what? {#2-a-decoder-only-model-first-blocks-future-positions}

At “love,” only “Cats” and “love” should be visible. Replace the third score with $-\infty$. The row changes from $(\ln 3,0,\ln 4)$ to $(\ln 3,0,-\infty)$.

In an autoregressive model like GPT, position $i$ can read itself and **every** earlier position. We can enforce this rule by adding a causal mask to the scores:

$$
M_{ij}=
\begin{cases}
0, & j\le i\\
-\infty, & j>i
\end{cases}
$$

Read across the rows. The first sees only “Cats,” the second also sees “love,” and only the third gets to see “naps”:

$$
S+M=
\begin{bmatrix}
s_{11} & -\infty & -\infty\\
s_{21} & s_{22} & -\infty\\
s_{31} & s_{32} & s_{33}
\end{bmatrix}
$$

Training can compute all three rows in parallel without leaking the answer into row two. A bidirectional encoder usually lets words see their right neighbors, though it may still need a padding mask.

### 3. Where do 75% and 25% come from? {#3-apply-softmax-to-every-row}

Exponentiate each score in row two and divide by the sum:

$$
\begin{aligned}
(e^{\ln 3},e^0,e^{-\infty})&=(3,1,0),\\
A_{2,:}&=\frac{(3,1,0)}{3+1+0}\\
&=(0.75,0.25,0).
\end{aligned}
$$

“Cats” gets three shares out of four and “love” gets one. The masked score doesn't even contribute to the denominator. **What if we set it to zero instead?** Since $e^0=1$, “naps” would still get one fifth of the weight.

Apply the same operation independently to each row to get the attention weights:

$$
\begin{gathered}
A=\operatorname{softmax}_{j}(S+M)
\end{gathered}
$$

The subscript $j$ means we normalize across columns. For each fixed row $i$,

$$
\sum_j A_{ij}=1
$$

Each row needs at least one visible position, and the visible scores must be finite. Mask everything and the denominator is zero. Ordinary softmax is undefined there; don't assume you'll get a row of zeros.

### 4. Mix the values {#4-use-that-row-of-weights-to-aggregate-all-values}

Read the last column of the table again. “Cats” contributes `[1.5, 0]`, “love” contributes `[0, 1]`, and “naps” contributes `[0, 0]`. They add up to `[1.5, 1]`, just as we calculated at the start. For all rows at once:

$$
O=AV,\qquad
\mathbf o_i=\sum_j A_{ij}\mathbf v_j
$$

Each entry in $A$ is a single number, but it multiplies a whole vector. Each output row therefore has $d_v$ coordinates, two in our example.

<!-- widget:sketch-row -->

Now try “No mask.” Head A splits the weight in the ratio $3:1:4$. “Naps” alone contributes $0.5\times[4,4]=[2,2]$. Add the first two contributions and the output becomes `[2.75, 2.5]`. The model would be making its prediction from a vector that already contains information from the answer.

**Can the two copies of “Thu” trade places?** Try the same weighted average on the registration question. Number the positions from 1 and treat each item as one token. Six prompt tokens are followed by the three target tokens used in training.

`notice / Thu / 6 / pm / question / answer:` → `Thu / 6 / pm`

Position 6 predicts position 7. In one head, position 2 scores $\ln 3$ and every other visible position scores 0. The six visible weights are $(1,3,1,1,1,1)/8$. Hold Q and K fixed and add 8 to one coordinate of a value vector.

<!-- widget:event-case -->

Change position 2 and the head output rises by $8\times 3/8=3$ in that coordinate. Change position 7 and it doesn’t move. Before the output projection, the change is just

$$
\Delta h_6=\sum_{j=1}^{9} A_{6j}\,\Delta v_j.
$$

That gives us a test for the causal mask. Even a huge change to the value at position 7 must leave row 6 alone. Set the three masked scores to zero instead of negative infinity and position 7 gets a weight of $1/11$. Now the answer leaks into its own prediction.

### 5. Change the query and join the heads {#5-every-head-computes-its-own-set-then-they-merge}

Head B uses $q_2=(0,\sqrt 2)$ at “love,” so only the second coordinate of each key matters. We've deliberately given the two heads identical key and value numbers to isolate the effect of changing the query. In standard multi-head attention (MHA), each head has its own Q, K, and V projections.

<div class="compact-table" markdown="1">

| Row two | Head A | Head B |
| --- | --- | --- |
| After exp | `[3, 1, 0]` | `[1, 3, 0]` |
| First two weights | 75%, 25% | 25%, 75% |
| Weighted sum | `[1.5, 1]` | `[0.5, 3]` |

</div>

**Take a weighted sum within each head, then concatenate the heads’ outputs.** At “love,” that gives us `[1.5, 1, 0.5, 3]`. The output projection $W_O$ can now mix features across heads. If we set $W_O$ to the identity, we get that same vector back.

We have three positions with four features each. Including the batch axis, each projection starts at `[1, 3, 4]`. Split the heads and transpose to get `[1, 2, 3, 2]`. One 2 counts heads, the other counts features per head. The weights have shape `[1, 2, 3, 3]`.

<details markdown="1">
<summary>What changes with four tokens and eight features?</summary>

Try one sequence of four tokens at model width eight. Split each projection into two heads and transpose: `[1, 4, 8]` becomes `[1, 2, 4, 4]` (batch, head, position, feature). Each head gets a 4 × 4 weight matrix because there are four *positions*, not because each head happens to have four features. Shorten the sequence to three tokens: the weight matrix becomes 3 × 3, but each head still returns four features per position. Joining the heads gives eight again.

</details>

Looking back at the second row, $S$ holds the scores, $A$ the proportions, and $O$ the vectors each head returns:

$$
\begin{gathered}
S=QK^\top/\sqrt{d_k},\\
A=\operatorname{softmax}_{\rm row}(S+M),\\
O=AV.
\end{gathered}
$$

One useful check: if we accidentally hide “love” from itself as well, head A gets weights `[1, 0, 0]` and returns exactly `[2, 0]`, the value at “Cats.” We'll see this very bug in [cached decoding](#cached-causal-mask).

> Softmax introduces a nonlinearity that controls how positions exchange information. The feed-forward network (FFN) applies a nonlinear transformation to the features within each position.

To implement this, trace [one row of scores](#1-compute-one-scalar-score-for-every-pair-of-tokens) through [the output projection](#5-every-head-computes-its-own-set-then-they-merge), then [check against the library](#experiment-verify-three-equivalent-implementations). For cache sizes, [compare MHA, GQA and MQA](#compare-heads).

## Can one head produce any vector? {#what-a-single-head-computes}

<!-- path:step -->

Combine the three operations for one head and you get the familiar equation. For the moment, leave out the mask so all positions are visible:

$$
\begin{gathered}
\text{Attention}(Q,K,V)\\
= \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\end{gathered}
$$

To keep the mask, add it back before taking exponentials. For a single query at position $i$, $\alpha_{ij}$ is the entry we called $A_{ij}$:

$$
\begin{gathered}
s_{ij}=\mathbf q_i^\top\mathbf k_j/\sqrt{d_k},\\
\alpha_{ij}=\frac{\exp(s_{ij}+M_{ij})}
{\sum_{\ell=1}^{T}\exp(s_{i\ell}+M_{i\ell})},\\
\mathbf o_i=\sum_j\alpha_{ij}\mathbf v_j.
\end{gathered}
$$

Could we get `[2, 4]` at “love” just by changing the weights? As long as “naps” is masked, giving “Cats” a fraction $p$ leaves only $1-p$ for “love.” The result has to be $(2p,4(1-p))$. Getting 2 in the first coordinate takes all the weight, leaving zero for the second.

Plot the two outputs `[1.5, 1]` and `[0.5, 3]`. Both lie on the line segment from `[2, 0]` to `[0, 4]`. This is a **convex combination**: the weights vary with the input but stay nonnegative and sum to one. That guarantee applies to a single head without attention dropout, before the output projection. It doesn't extend to a whole Transformer block with projections and residual connections.

## Why divide by $\sqrt{d_k}$ {#why-divide-by-sqrtd_k}

<!-- path:step -->

Head A gave “Cats” 75% of the weight. Skip the division by $\sqrt 2$ and the gap between visible scores grows from $\ln 3$ to $\sqrt 2\ln 3$. The weight on “Cats” rises to $3^{\sqrt 2}/(3^{\sqrt 2}+1)$, about **82.5%**, even though the words and dot products haven't changed.

For a head of width 64, the difference can be stark. Take two dot products of 8 and −8:

| Treatment | Input to softmax | Weights on the two positions |
| --- | --- | --- |
| No scaling | `[8, −8]` | About `[0.9999999, 0.0000001]` |
| Divide by $\sqrt{64}=8$ | `[1, −1]` | About `[0.881, 0.119]` |
| Subtract the maximum only | `[0, −16]` | Same as the first row |

Without scaling, the second position barely contributes. Scaling helps prevent the distribution from getting too sharp just because the head is wider. A model can still learn a big gap when it needs to focus on one token.

The last row shows why subtracting the maximum serves a different purpose. **Dividing by 8 changes the gap. Subtracting 8 doesn't.** Subtraction makes overflow less likely. Even `[1000, 1000]` becomes `[0, 0]` after subtracting the maximum and still gives `[0.5, 0.5]`.

<!-- widget:step-sqrt-dk -->

<details markdown="1">
<summary>Why a square root? Work through the variance</summary>

Assume $q_1,\ldots,q_{d_k},k_1,\ldots,k_{d_k}$ are **all mutually independent**, each with mean zero and variance one. For one product:

$$
\begin{gathered}
\mathbb E[q_i k_i]=0,\\
\mathbb E[q_i^2]\mathbb E[k_i^2]=1,\\
\operatorname{Var}(q_i k_i)=1.
\end{gathered}
$$

The covariance between distinct products is zero, so:

$$
\begin{aligned}
\operatorname{Var}(q^\top k)&=d_k,\\
\operatorname{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right)&=1.
\end{aligned}
$$

At dimension 64, the unscaled dot product has standard deviation 8. Dividing by 8 brings that to one. Dividing by 64 would instead give variance $1/64$. This is a scale adjustment, not an average of the 64 terms.

That is the motivation in [Transformer §3.2.1](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1). Learned Q/K need not retain these properties. For a counterexample, set $q=k$: with zero-mean, unit-variance components, $q^\top k$ now has expectation $d_k$, not zero. Unit component variance alone is not enough.

</details>

<details markdown="1">
<summary>What happens to gradients when the weights become sharp?</summary>

For softmax weights $\alpha$ and input scores $z$:

$$
\frac{\partial\alpha_i}{\partial z_j}=\alpha_i(\delta_{ij}-\alpha_j).
$$

With two positions, $\partial\alpha_1/\partial z_1=\alpha_1(1-\alpha_1)$. It is 0.25 when the weight is 0.5 and approaches zero as the weight approaches one. For bounded values and upstream gradients, the gradient reaching the scores through the attention weights becomes small.

This concerns **the gradient path through attention**, not every gradient in the network. It also differs from a classification head with softmax + cross-entropy, whose logit gradient is predicted probability minus the label. A confident wrong prediction can still produce a large gradient there.

</details>

Use the **head dimension $d_k$**. Our model is four features wide, but each dot product sums just two terms, so we divide by $\sqrt 2$, not $\sqrt 4$. For models with QK normalization or a learned temperature, check the actual formula. Scaling alone doesn't guarantee stable training.

### Backpropagation: can the other word change the loss? {#softmax-backward}

Take the first coordinate of head A's output as a toy loss: $\ell=2\alpha_{21}=1.5$. The value for “love” is `[0, 4]`, so it contributes nothing directly to this coordinate. Could raising its score still change the loss?

Yes. Both words share a denominator. More weight on “love” leaves less for “Cats,” so the loss goes down. Differentiating with respect to the scores before masking gives

$$
\begin{aligned}
\partial\ell/\partial s_{21}&=2(0.75)(1-0.75)=0.375,\\
\partial\ell/\partial s_{22}&=-2(0.75)(0.25)=-0.375.
\end{aligned}
$$

Changing the raw score of the masked third token has no effect, so its gradient is zero. For another quick check, split the weights evenly and take just the first weight as the loss. The gradients are $(0.25,-0.25)$, not $(0.25,0)$.

<details markdown="1">
<summary>Turn this into a backward rule for any row</summary>

Let $g_i=\partial\ell/\partial\alpha_i$ be the gradient arriving from downstream computation. Multiplying it by the preceding Jacobian gives:

$$
\frac{\partial\ell}{\partial z_j}
=\alpha_j\left(g_j-\sum_i\alpha_i g_i\right).
$$

`g * alpha * (1 - alpha)` retains only the diagonal terms and misses interactions between positions. [FlashAttention Appendix B.2](https://arxiv.org/html/2205.14135v2#A2.SS2) also uses the full softmax backward in its attention derivation. This NumPy example handles a row without dropout; it is not a FlashAttention kernel.

```python
import numpy as np

def softmax_backward(probabilities, upstream):
    weighted_mean = np.sum(probabilities * upstream, axis=-1, keepdims=True)
    return probabilities * (upstream - weighted_mean)

probabilities = np.array([0.5, 0.5])
assert np.allclose(softmax_backward(probabilities, np.array([1.0, 0.0])),
                   [0.25, -0.25])
assert np.allclose(softmax_backward(probabilities, np.ones(2)), [0.0, 0.0])
```

The second check is easy to remember: if the loss sums all weights, it is always one, so its gradient is zero. Keeping only diagonal terms would incorrectly return $(0.25,0.25)$. Inputs must be normalized along the same axis and match the upstream gradient's shape. An all-masked row is still outside this example's domain.

</details>

## Can one wider head replace two? {#why-use-multiple-heads-the-goal-is-not-more-dimensions}

<!-- path:step -->

Both coordinates of head A use a 75/25 split. Give it four coordinates and all four still have to use that same split. Two heads can use 3:1 for the first pair and 1:3 for the second.

$$
\begin{gathered}
\text{head}_i=\\
\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V),\\
\operatorname{MultiHead}=\\
\operatorname{Concat}(\text{head}_1,\ldots,\text{head}_h)W^O.
\end{gathered}
$$

$\operatorname{Concat}$ joins the feature axes. Here $W^O$ is the output projection $W_O$ from our example. At fixed total width, projections and the two attention matrix products take roughly the same amount of arithmetic. Storing a full weight matrix per head or launching separate kernels can still add memory or scheduling costs.

### 1. What do all 512 features share? {#1-the-core-of-multi-head-multiple-sets-of-attention-relations}

Suppose $d_{\text{model}}=512$. One full-width attention head computes

$$
\begin{gathered}
A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{512}}\right)\\
O=AV.
\end{gathered}
$$

At “love,” head A used the same 75/25 split for both coordinates. A 512-dimensional head still uses just one split for all 512 coordinates at that position.

Consider “Ming gave Hong a book because she loves reading.” At “she,” the model might use the name “Hong” to resolve the pronoun, the role of the recipient to interpret the sentence, and the nearby “because” for syntax. One head can encode several of these clues in its values, but it still has to mix the positions in the same proportions for every channel.

Multi-head lets head $i$ learn its own projections and weights:

$$
\begin{gathered}
Q_i=XW_i^Q\\
K_i=XW_i^K\\
V_i=XW_i^V,
\end{gathered}
$$

$$
A_i=\operatorname{softmax}\!\left(\frac{Q_iK_i^\top}{\sqrt{d_k}}\right).
$$

Heads can learn different matrices $A_1,\ldots,A_h$. Now one group of features can draw heavily on “Hong” while another draws on nearby words. These are possible patterns, not assigned jobs. Several heads can learn similar patterns.

### 2. Why eight heads of width 64? {#2-splitting-dimensions-controls-the-budget}

The original model uses $d_{\text{model}}=512$ and $h=8$, usually with

$$
d_k=d_v=\frac{512}{8}=64,
$$

so $8\times64=512$. If all eight heads kept the full 512 dimensions, parameters and
compute would grow substantially; splitting the total width is what yields eight
sets of relations at roughly the budget of a single head.

A full-width single-head projection has

$$
W_Q,W_K,W_V\in\mathbb{R}^{512\times512}.
$$

Each multi-head projection is $512\times64$, and eight of them still total

$$
8\times(512\times64)=512\times512.
$$

Standard MHA therefore has about $4d_{\text{model}}^2$ parameters across Q, K, V,
and the output projection, independent of head count. For each of Q, K, and V, one
large matrix multiplication can produce all heads, followed by a reshape and transpose
to `(B, H, T, d_head)`, rather than eight small projections in sequence. This page's
code computes Q, K, and V separately: three projections at this stage, not one GEMM
for the entire MHA operation.

In self-attention, all three share the input $X$, so their weights can also be concatenated
to fuse QKV projection into one GEMM: $X[W_Q\;W_K\;W_V]=[XW_Q\;XW_K\;XW_V]$.
The result is then split into Q, K, and V. The output projection $W_O$ remains a separate
operation; QKV fusion is an implementation choice, not a consequence of splitting heads.

### 3. Do more heads always help? {#3-expressivity-is-not-a-generalization-guarantee}

What if head B learned exactly the same projections as head A? We would concatenate two copies of `[1.5, 1]`. Having two heads gives us the option to learn different matching rules and different summaries. It doesn't guarantee that the model will use that capacity or generalize better.

At fixed width, each extra head leaves fewer dimensions per head. Some heads end up doing similar work and can be pruned with little loss on a particular task. The model can also overfit.

Suppose one head attends strongly to “Apple” in a story about a phone. That alone doesn't establish that it handles the company and another head handles the fruit. To test a claim about what a head does, change its activations and measure the effect. For an example, see [activation patching on the IOI task](../../11-frontier/interpretability/circuits.en.md).

## MHA, GQA and MQA: which heads share keys and values? {#compare-heads}

<!-- path:optional -->

Back in “Cats love naps,” we gave both heads the same key and value numbers. Their different queries produced different weights. Could we deliberately share one set of keys and values and cache it only once?

One decoder layer has read four tokens and is about to read a fifth. It has eight query heads; each key and each value is 64 elements wide. Change only which heads share K/V. How much does one more token add to the cache?

<!-- widget:sketch-heads -->

<details class="plot-table" markdown="1">
<summary>Compare the arithmetic for all three layouts</summary>

| Layout | Where do the eight query heads get their K/V? | New cache elements per token |
| --- | --- | ---: |
| MHA | Each head gets its own pair | 8 × 2 × 64 = 1,024 |
| Grouped-query attention (GQA) | Four heads share a pair; two pairs in all | 2 × 2 × 64 = 256 |
| Multi-query attention (MQA) | All eight share one pair | 1 × 2 × 64 = 128 |

</details>

Those are **elements in one layer for one sequence**, not bytes or total GPU memory. Sharing keys and values doesn't force two queries to agree: one head can still put most of its weight on the first token and another on the fourth. [GQA paper](https://aclanthology.org/2023.emnlp-main.298/)

Now change a different rule. With a three-token **sliding window** that includes the current token, position five can read positions three, four and five. That changes *which tokens are visible*. [FlashAttention](https://arxiv.org/abs/2205.14135) instead changes how the computation is tiled to reduce memory traffic; it doesn't impose a shorter window. These choices can be combined. Try changing the head counts in the [Transformer Lab](../transformer-lab.en.md#tx-kv-heads), or follow [one attention implementation from MHA to GQA and MLA](../../learn/ml-exercises/attention-ladder.en.md).

## The six places a from-scratch implementation goes wrong {#the-six-places-a-from-scratch-implementation-goes-wrong}

<!-- path:optional -->

If head A doesn't match the diagram, print the second row. Does “naps” have zero weight? Do the other two weights sum to one? Use those clues to narrow down which step went wrong.

| # | Trap | Correct |
| --- | --- | --- |
| 1 | reshape order | `view(B,T,H,dh).transpose(1,2)`, **not** `view(B,H,T,dh)` |
| 2 | mask timing | usually mask before softmax; zeroing weights afterwards without renormalizing is not equivalent |
| 3 | mask value | set blocked logits to $-\infty$; setting them to zero still assigns weight, and adding zero changes nothing |
| 4 | softmax numerical stability | subtract each row's max first |
| 5 | the divisor | $\sqrt{d_\text{head}}$, not $\sqrt{d_\text{model}}$ |
| 6 | merging heads | `transpose(1,2).contiguous().view(...)`, or `reshape`, which copies if needed; transposed strides may be incompatible with `view` |

**Why #1 must be that way.** The projection's output is `(B, T, d_model)`, where the `d_model` dimension holds the $h$ heads laid **end to end**. Split the last dimension into `(H, dh)` first, then move `H` forward. A direct `view(B,H,T,dh)` mixes the time and head dimensions: the output has the expected shape, but values are assigned to the wrong positions and heads, with no error raised.

**Check the mask with two scores.** Softmax of `[0, 0]` is `[0.5, 0.5]`. Allowing only the first position gives `[1, 0]` when masked before softmax. Zeroing the second weight afterwards gives `[0.5, 0]`, shrinking the output. Dividing by the remaining weight sum recovers `[1, 0]` mathematically, but that sum can underflow in finite precision. Masking before softmax avoids this issue. The teaching code rejects entirely masked rows instead of silently producing NaNs.

On the site, the from-scratch and framework code below carries the same numbers next to these six places.

## Does our implementation match the library? {#experiment-verify-three-equivalent-implementations}

<!-- path:optional -->

Try the diagram's numbers with the NumPy function below. Pass only the query at “love,” but all three keys and values. One query needs just one row of the mask. Check that row before debugging how the whole layer splits and joins heads.

<details class="code-drop" markdown="1">
<summary><b>From scratch</b> · pure NumPy, no framework</summary>

Start with Q/K/V, masking, and splitting and merging heads. As in the full script, softmax computes and returns probabilities in at least FP32, avoiding FP16 summation overflow on long rows. Negative infinity marks blocked positions; NaN, positive infinity, and entirely blocked rows are rejected.

<!-- code fold="5-15: convert to at least FP32; reject non-real values, NaN, +inf and fully masked rows" mark="41:1 26:2,3 16:4 24:5 47:6" -->
```python
import numpy as np

def softmax(logits, axis=-1):
    values = np.asarray(logits)
    if values.dtype.kind not in "biuf":
        raise ValueError("Expected real logits")
    converted = values.astype(np.result_type(values.dtype, np.float32), copy=False)
    if values.dtype.kind in "iu" and any(
            int(original) != int(floating) for original, floating in zip(values.flat, converted.flat)):
        raise ValueError("Integer logits must be exactly representable in the computation dtype")
    values = converted
    if np.any(np.isnan(values) | np.isposinf(values)):
        raise ValueError("Logits must be finite or -inf for masked positions")
    if np.any(np.all(np.isneginf(values), axis=axis)):
        raise ValueError("Each query must have at least one allowed key")
    shifted = values - np.max(values, axis=axis, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=axis, keepdims=True)


def attention(q, k, v, mask=None):
    """q,k,v: (B, H, T, d_head)   mask: True = blocked"""
    d = q.shape[-1]
    scores = q @ k.swapaxes(-2, -1) / np.sqrt(d)      # (B, H, Tq, Tk)
    if mask is not None:
        scores = np.where(mask, -np.inf, scores)      # before the softmax
    w = softmax(scores, axis=-1)
    return w @ v, w

class MultiHeadAttention:
    def __init__(self, d_model, n_head, seed=0):
        assert d_model % n_head == 0
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(d_model)
        self.n_head, self.d_head = n_head, d_model // n_head
        self.Wq, self.Wk, self.Wv, self.Wo = (
            rng.uniform(-s, s, (d_model, d_model)) for _ in range(4))

    def split(self, x):                               # (B,T,C) -> (B,H,T,dh)
        b, t, _ = x.shape
        return x.reshape(b, t, self.n_head, self.d_head).transpose(0, 2, 1, 3)

    def __call__(self, x, mask=None):
        q, k, v = self.split(x @ self.Wq), self.split(x @ self.Wk), self.split(x @ self.Wv)
        out, w = attention(q, k, v, mask)
        b, h, t, dh = out.shape
        out = out.transpose(0, 2, 1, 3).reshape(b, t, h * dh)   # merge heads
        return out @ self.Wo, w

def causal_mask(t):
    return np.triu(np.ones((t, t), dtype=bool), k=1)  # strict upper triangle = the future
```

Reproduce the diagram with two heads and one query position per head. We supply only one set of keys and values so NumPy broadcasts it across both heads. Here `True` blocks a position. SDPA uses the opposite convention below.

```python
queries = np.sqrt(2) * np.eye(2)[None, :, None, :]
keys = np.log([[3, 1], [1, 3], [4, 4]])[None, None, :, :]
values = np.array([[2., 0.], [0., 4.], [4., 4.]])[None, None, :, :]
blocked = np.array([False, False, True])
outputs, weights = attention(queries, keys, values, blocked)
np.testing.assert_allclose(weights[0, :, 0], [[.75, .25, 0], [.25, .75, 0]])
np.testing.assert_allclose(outputs[0, :, 0], [[1.5, 1], [.5, 3]])
unmasked, _ = attention(queries, keys, values)
np.testing.assert_allclose(unmasked[0, 0, 0], [2.75, 2.5])
```

Full runnable version, with shape printouts and self-checks: [`../code/attention_numpy.py`](../code/attention_numpy.py)

</details>

<details class="code-drop" markdown="1">
<summary><b>With a framework</b> · PyTorch, what you would actually write in a codebase</summary>

<!-- code mark="15:1 20:2,3 18:5 25:6" -->
```python
import math, torch, torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, bias=False):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head, self.d_head = n_head, d_model // n_head
        self.wq = nn.Linear(d_model, d_model, bias=bias)
        self.wk = nn.Linear(d_model, d_model, bias=bias)
        self.wv = nn.Linear(d_model, d_model, bias=bias)
        self.wo = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        split = lambda p: p(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        q, k, v = split(self.wq), split(self.wk), split(self.wv)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if mask is not None:
            att = att.masked_fill(mask, float("-inf"))
        if torch.isneginf(att).all(dim=-1).any():
            raise ValueError("Each query must have at least one allowed key")
        att = att.softmax(dim=-1)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)   # merge heads
        return self.wo(y), att

def causal_mask(t, device=None):
    return torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1)
```

</details>

<details class="code-drop" markdown="1">
<summary><b>SDPA</b> · when you switch APIs, does True still mean “block”?</summary>

When switching to SDPA, **carry the mask across too**. This example uses boolean `True` for blocked positions; PyTorch SDPA uses `True` for allowed positions (2.14 documentation, checked October 2026), the opposite convention. With a valid mask, and when only the output is needed, the core call is:

```python
import torch.nn.functional as F

output = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=None if mask is None else ~mask,
    dropout_p=0.0,
)
```

It returns per-head outputs, not attention weights; head merging and output projection are still needed. Fused-kernel selection depends on device, dtype, and input support: calling SDPA does not guarantee FlashAttention. The teaching implementation's row checks aid debugging, not performance. See the [PyTorch 2.14 SDPA reference](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html).

</details>

[`../code/attention_torch.py`](../code/attention_torch.py) runs **four implementations** on the same set of weights and checks them against one another:

```
  from-scratch vs F.scaled_dot_product_attention : 1.19e-07
  from-scratch vs nn.MultiheadAttention          : 1.19e-07
  every attention row sums to 1                  : 1.19e-07
  weight on any future position                  : 0.00e+00
  from-scratch torch vs pure NumPy              : 1.19e-07
```

Getting the from-scratch version to match `nn.MultiheadAttention` matters more than merely "it runs". When they disagree, locating the difference is itself an effective debugging exercise. `nn.MultiheadAttention` stores $W_Q, W_K, W_V$ as one concatenated `in_proj_weight`, while `nn.Linear` stores $(out, in)$, so moving weights to NumPy needs a transpose.

One matching output is a useful start, not a complete migration test. Check these next:

| Check | Easy mistake to miss |
| --- | --- |
| Parameters | With `bias=True`, copy the Q/K/V and output biases too. Weights alone do not define the same model. |
| Numerical setup | Match the module's device and dtype. CPU float64 helps isolate mistakes before checking errors at the intended precision. |
| Allowed positions | This example and `nn.MultiheadAttention` use boolean `True` to block a key; SDPA uses the opposite meaning. |
| Gradients | Compare input gradients under the same scalar loss. For the handwritten and SDPA paths, also compare gradients of their shared parameters. |

The script's `library_version` creates a separate module and copies the parameters for comparison. Its parameter gradients do not flow back to the original `mha`. Tests cover bias, float32 / float64, per-head masks, and gradients across the three PyTorch paths; the NumPy comparison remains a small bias-free fixture. Dropout is off throughout. These are correctness checks, not speed or memory benchmarks. See the [PyTorch 2.14 MultiheadAttention API](https://docs.pytorch.org/docs/2.14/generated/torch.nn.MultiheadAttention.html) for its conventions.

The same attention, changed a few lines at a time: causal, GQA and MLA, each checked against the step before, in [one attention, five ways](../../learn/ml-exercises/attention-ladder.en.md).

## Where does the causal mask start with a KV cache? {#cached-causal-mask}

<!-- path:optional -->

Suppose “Cats” is already cached and we feed in only “love.” We have just one query, but it still needs to see both words. Head A should return `[1.5, 1]`. Treat that query as the first position of the entire sentence and it can see only “Cats,” giving the wrong answer, `[2, 0]`.

Now append two tokens at a time. Switching to zero-based indices to match the code, positions 0, 1, 2 are cached and positions 3 and 4 are new. We compute just two queries against five keys.

The rule is still “do not read the future.” The difference is that **query row 0 now represents position 3**, not position 0 in the full sequence.

| New query position | key 0 | key 1 | key 2 | key 3 | key 4 |
| --- | --- | --- | --- | --- | --- |
| 3 | Allow | Allow | Allow | Allow | Block |
| 4 | Allow | Allow | Allow | Allow | Allow |

To make the error visible, set all Q/K scores to zero and use values `[10, 20, 30, 40, 50]`. Attention becomes a plain average of the allowed values.

<figure class="worked-update worked-update--pairs" lang="en" id="cached-mask-output">
  <figcaption>With a cached prefix, query row number is not sequence position.</figcaption>
  <ol>
    <li><small>Aligned to actual positions</small><strong>25, then 30</strong><span>Position 3 reads the first four values; position 4 reads all five.</span></li>
    <li><small>Wrong upper-left triangle</small><strong>10, then 15</strong><span>The two rows read only one and two values, losing valid history.</span></li>
  </ol>
</figure>

As of PyTorch 2.14 (documentation checked October 2026), `F.scaled_dot_product_attention(..., is_causal=True)` uses **upper-left alignment** for a non-square mask. It does not infer that the queries belong at the end of the KV sequence. Here, construct `attn_mask` from actual positions and leave `is_causal` off. This is an API-specific convention, not a claim that every attention kernel uses the same alignment. [SDPA documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html)

<details class="code-drop" markdown="1">
<summary>Check the four numbers in PyTorch</summary>

```python
import torch
import torch.nn.functional as F

def cached_attention_example():
    query = torch.zeros(1, 1, 2, 2, dtype=torch.float64)
    key = torch.zeros(1, 1, 5, 2, dtype=torch.float64)
    value = torch.tensor([10., 20., 30., 40., 50.], dtype=torch.float64)
    value = value.view(1, 1, 5, 1)
    query_positions = torch.tensor([3, 4])
    key_positions = torch.arange(5)
    allowed = key_positions[None, :] <= query_positions[:, None]
    aligned = F.scaled_dot_product_attention(
        query, key, value, attn_mask=allowed, dropout_p=0.0,
    )
    upper_left = F.scaled_dot_product_attention(
        query, key, value, is_causal=True, dropout_p=0.0,
    )
    return aligned, upper_left, allowed

aligned, upper_left, allowed = cached_attention_example()
torch.testing.assert_close(aligned.flatten(), torch.tensor([25., 30.], dtype=torch.float64))
torch.testing.assert_close(upper_left.flatten(), torch.tensor([10., 15.], dtype=torch.float64))
print(aligned.flatten().tolist(), upper_left.flatten().tolist())
```

</details>

If only position 4 is new and all five supplied keys are valid, there is no future key to block, so no causal mask is needed. **Padding, sliding windows, or different sequence lengths in a batch can invalidate that shortcut.** Also, functional SDPA takes dropout from `dropout_p`; calling `eval()` on an enclosing module does not automatically change that argument to zero.

This example isolates the mask, not an entire decoder. A full model also needs correct RoPE positions, cache identity, and matching logits with and without caching. Continue in [KV cache](../deep-dives/kv-cache-and-inference.en.md).

## Common questions {#common-interview-questions}

<!-- path:optional -->

<details class="interview" markdown="1">
<summary>How many parameters does multi-head attention have? <span class="qa-given">Given: The model has width $d$ and $h$ heads of width $d/h$. Count the query, key, value and output weights, excluding biases.</span></summary>

Each head needs $d\times(d/h)$ query weights, so all $h$ heads together use $h\times d\times(d/h)=d^2$. Keys and values each add another $d^2$. Concatenating the heads restores width $d$, so the output projection also uses $d^2$. That gives **$4d^2$ weights** before biases, independent of the head count as long as the model width stays fixed.

</details>

<details class="interview" markdown="1">
<summary>What is the time and memory complexity? <span class="qa-given">Given: Use $B$ sequences of $n$ tokens each, model width $d$ and $h$ heads. Include projections in the full self-attention forward pass. For memory, count only the stored attention weights.</span></summary>

Here $n$ is the sequence length called $T$ above. The four projections process $Bn$ vectors at a total cost of $O(Bnd^2)$. Each head scores $n^2$ pairs with dot products of width $d/h$. Across the batch and all heads, that costs $O(Bn^2d)$. Applying the weights to V costs the same order, giving **$O(Bnd^2+Bn^2d)$** time overall.

Storing one $n\times n$ weight matrix per head per sequence takes $O(Bhn^2)$ elements. FlashAttention uses tiles so it need not write the full matrices to GPU memory. Dense attention still takes quadratic work in sequence length, and the other activations, KV and parameters still need storage.

</details>

<details class="interview" markdown="1">
<summary>Why do Q and K use two different matrices? Can they be shared? <span class="qa-given">Given: Use self-attention on $n$ tokens, with Q and K both of shape $n\times d_k$. Omit positional transforms and masking. Compare symmetry before and after softmax.</span></summary>

They can be shared, but that restricts the matching function. In this self-attention example without extra positional transformations, Q=K makes the raw scores $QQ^\top$ symmetric. Row-wise softmax uses different denominators, so the final weights need not be symmetric. Separate projections let even the raw scores differ by direction; symmetric scores do not imply symmetric attention weights.

Set $Q=K$ and leave out masks and position biases. If all vectors are identical, every score in a row is the same and the weights are uniform. If the vectors are mutually orthogonal with equal nonzero norm, the diagonal score is largest, but the weights approach the identity only when the scaled diagonal score dominates the others. In general it is the dot product that matters: a position need not attend only to itself.

These internal coordinates are also not unique. For any invertible $R$, setting $Q'=QR$ and $K'=KR^{-\top}$ still gives $Q'K'^\top=QK^\top$: a different internal basis, the same function. Interpreting a single entry of $W_Q$ in isolation is therefore usually meaningless; what matters is the function the projection implements and its causal effect on the output.

</details>

<details class="interview" markdown="1">
<summary>Why doesn't V take part in the scoring?</summary>

Separate projections allow matching features to differ from the content being transmitted. Matching might emphasize entity type while values retain particular attributes. Q/K/V all come from the input, so content already affects scores. Involving V in scoring does not inherently cause collapse; the standard design simply separates these computational roles.

</details>

<details class="interview" markdown="1">
<summary>Can multiple heads collapse into one?</summary>

Some heads can be redundant. [Head-pruning research](https://arxiv.org/abs/1905.10650) removed subsets of heads with little performance change in some models and tasks. That does not imply that most heads can safely be removed from any model: head selection, fine-tuning, and evaluation data all matter.

</details>

<details class="interview" markdown="1">
<summary>Why must the mask be added before the softmax? Would filling with 0 work? <span class="qa-given">Given: The scores are $[-2,-1]$. Mask the second key with negative infinity, then with zero. How much weight does the first key get in each case?</span></summary>

With $-\infty$ in the second slot, the first key gets weight 1. With zero, its weight drops to $e^{-2}/(e^{-2}+1)\approx0.119$. The key we meant to hide gets about 88% of the weight.

Adding zero to a blocked logit does not mask it. Setting it to zero still leaves an unnormalized weight of $e^0=1$. Setting it to $-\infty$ before softmax removes it from the denominator. Zeroing weights after softmax and renormalizing is mathematically equivalent on a nonempty allowed support, but zeroing alone is not, and numerical stability is harder to handle.

</details>

## Self-check {#self-check}

<div class="taste-check">
  <strong>Try these four questions without looking at the equations:</strong>
  <ol>
    <li>Write scaled dot-product attention without looking at code, then use two scores to compare masking first with only zeroing weights after softmax. <span class="qa-given">Given: Use a single head with query and key width $d_k$. Both scaled scores are zero. Mask the second key and do not renormalize after zeroing.</span></li>
    <li>Why is the divisor $\sqrt{d_\text{head}}$ rather than $\sqrt{d_\text{model}}$? What happens without it? <span class="qa-given">Given: Split $d_\text{model}=d$ across $h$ equal heads of width $d_\text{head}$. Assume independent query and key coordinates with mean 0 and variance 1.</span></li>
    <li>How do the results of <code>view(B,T,H,dh).transpose(1,2)</code> and <code>view(B,H,T,dh)</code> differ? Why does the latter raise no error yet get everything wrong? <span class="qa-given">Given: The two token vectors [0,1,2,3] and [4,5,6,7] are contiguous. Batch B=1, length T=2, heads H=2, width per head dh=2.</span></li>
    <li>By what factor does multi-head attention multiply the parameter count? <span class="qa-given">Given: Keep input and output width $d$ fixed. Compare one head with $h$ heads of width $d/h$. Count all four projection matrices and no biases in either case.</span></li>
  </ol>
</div>

## Next {#next}

Without positional information or an order-dependent mask, self-attention is **permutation-equivariant**: reorder the inputs and the outputs follow that order, rather than staying unchanged. A causal mask already distinguishes earlier from later positions; positional encodings provide more direct position information. Next, see how [residual connections](residual-connections.en.md) and [normalization](normalization.en.md) help training, then assemble the block in [the vanilla Transformer](vanilla-transformer.en.md).

The equations start from [Attention Is All You Need §3.2](https://arxiv.org/abs/1706.03762); the tiled memory optimization is explained in [FlashAttention](https://arxiv.org/abs/2205.14135).

## Quick learning: multi-head attention in one sentence and its boundary conditions {#quick-learning-multi-head-attention-in-one-sentence-and-its-boundary-conditions}

<details class="interview" markdown="1">
<summary>Match, normalize, aggregate, and why multiple heads exist</summary>

**Quick memory**: Q and K decide where to read; V decides what content is read. Each head uses its own projections to learn different relations; multiple heads do not simply enlarge total width.

**Reference answer**

> Every query takes scaled dot products with all keys, applies a mask and row-wise softmax, then uses those weights to aggregate values. Q and K must share their last dimension for the dot product; V only determines output width. Multiple heads learn different relations in parallel under a fixed compute budget, and $W_O$ mixes their concatenated outputs.

<details markdown="1">
<summary><b>Deep dive</b>: what happens if Q equals K?</summary>

Before softmax, the Gram matrix $QQ^\top$ is symmetric and positive semidefinite. Row-wise softmax uses a different denominator per row, so the final attention matrix is generally not symmetric. Forcing $W_Q=W_K$ also removes some directional matching freedom; separate projections let “who queries whom” score differently from the reverse direction.

</details>
</details>
