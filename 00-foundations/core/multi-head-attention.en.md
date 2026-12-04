# Multi-head attention: from equations to implementation

[中文](multi-head-attention.md) · **English**

Take three quarters of `[2, 0]` and one quarter of `[0, 4]`. They add up to `[1.5, 1]`. An attention head mixes values this way, but it works out the proportions from the input. Multi-head attention (MHA) lets each head choose its own mix.

On a first pass, follow [one row of scores](#1-compute-one-scalar-score-for-every-pair-of-tokens) through to [the output projection](#5-every-head-computes-its-own-set-then-they-merge). Then [compare head layouts on the same input](#compare-heads). If you're implementing attention, go straight to [the reference check](#experiment-verify-three-equivalent-implementations) or [the mask for cached decoding](#cached-causal-mask).

## The core computation: match and aggregate information {#the-core-computation-match-and-aggregate-information}

Each position compares its **query vector** with the **key vectors** at all visible positions. A higher matching score gives that position's **value vector** more weight in the output. The result is a weighted average of the values.

Each head uses its own projections to compute a weighted result, and the results are concatenated. Some heads may learn patterns such as proximity or coreference, but those roles are neither assigned in advance nor guaranteed to be individually interpretable.

## What the attention matrix represents {#what-the-attention-matrix-represents}

Start with self-attention: $Q$, $K$, and $V$ are three learned linear projections of the same input $X$. Cross-attention can instead obtain K/V from another sequence; see [the vanilla Transformer](vanilla-transformer.en.md).

$$
\begin{gathered}
Q=XW_Q\\
K=XW_K\\
V=XW_V
\end{gathered}
$$

They are not three individual dimensions with assigned meanings. This example sets $d_v=d_k$: with $T$ tokens, $Q,K,V$ each have shape $(T,d_k)$, although V can have a different width in general. Their **computational roles** differ: Q/K compute the weights; V supplies the vectors to aggregate.

The full computation has only the following five steps.

### 1. Compute one scalar score for every pair of tokens {#1-compute-one-scalar-score-for-every-pair-of-tokens}

$$
S=\frac{QK^\top}{\sqrt{d_k}},\qquad
S_{ij}=\frac{\mathbf q_i^\top\mathbf k_j}{\sqrt{d_k}}
$$

$S$ has shape $(T,T)$; this is the attention score matrix. Row $i$ means “where the current position $i$ wants to fetch information from”; column $j$ means “candidate source position $j$”. Each cell $S_{ij}$ is just one scalar; **$V$ has not been used yet.**

### 2. A decoder-only model first blocks future positions {#2-a-decoder-only-model-first-blocks-future-positions}

When GPT predicts the next token at position $i$, it may use only position $i$ and everything to its left. The causal mask is written

$$
M_{ij}=
\begin{cases}
0, & j\le i\\
-\infty, & j>i
\end{cases}
$$

For three tokens the score matrix becomes:

$$
S+M=
\begin{bmatrix}
s_{11} & -\infty & -\infty\\
s_{21} & s_{22} & -\infty\\
s_{31} & s_{32} & s_{33}
\end{bmatrix}
$$

The mask does not restrict the model to the single previous token. It lets a position see **itself and every earlier token**, while hiding the future. Training computes all positions in parallel; without the upper-right triangle masked, earlier positions could read the correct answers that come later, and the training objective would leak information. A bidirectional encoder normally has no causal mask, though it may still use a padding mask.

### 3. Apply softmax to every row {#3-apply-softmax-to-every-row}

$$
\begin{gathered}
A=\operatorname{softmax}_{j}(S+M)
\end{gathered}
$$

Softmax runs over the column index $j$, so every row satisfies

$$
\sum_j A_{ij}=1
$$

Because $e^{-\infty}=0$, masked positions receive zero weight. This assumes at least one allowed position per row, with finite scores at allowed positions. An entirely masked row has no valid normalization denominator; ordinary softmax cannot be expected to return zeros automatically. $A$ is the attention weight matrix: row $i$ specifies how much to take from each allowed position.

### 4. Use that row of weights to aggregate all values {#4-use-that-row-of-weights-to-aggregate-all-values}

$$
O=AV,\qquad
\mathbf o_i=\sum_j A_{ij}\mathbf v_j
$$

$QK^\top$ supplies scores, not weights. Masking and softmax turn a row of those scores into the weights used to mix $V$. Each weight is a scalar, but the mixture is a vector with $d_v$ components (here, $d_v=d_k$).

### 5. Every head computes its own set, then they merge {#5-every-head-computes-its-own-set-then-they-merge}

Each head has its own projections, score matrix, and attention weights, so heads can learn different ways of matching. The outputs of all heads are concatenated first, then projected through $W_O$ back to the model dimension.

Try one sequence of four tokens at model width eight. Split each projection into two heads and transpose: `[1, 4, 8]` becomes `[1, 2, 4, 4]` (batch, head, position, feature). Each head gets a 4 × 4 weight matrix because there are four *positions*, not because each head happens to have four features. Shorten the sequence to three tokens: the weight matrix becomes 3 × 3, but each head still returns four features per position. Joining the heads gives eight again.

The whole data flow compresses into one line:

$$
\begin{gathered}
S=QK^\top/\sqrt{d_k},\\
A=\operatorname{softmax}_{\rm row}(S+M),\\
O=AV.
\end{gathered}
$$

In the opening example, `[0.75, 0.25]` is one row of $A$, and `[2, 0]` and `[0, 4]` are two rows of $V$. Mask out the second position and the weights become `[1, 0]`; now the output is just `[2, 0]`.

> The softmax in MHA does provide nonlinearity, but it mainly decides “whom to communicate with” along the token dimension. The FFN activation instead performs a nonlinear transformation along each token's feature dimension; the two play different roles.

## What a single head computes {#what-a-single-head-computes}

$$
\begin{gathered}
\text{Attention}(Q,K,V)\\
= \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\end{gathered}
$$

Broken down to a single query $\mathbf{q}_i$:

$$
\begin{gathered}
s_{ij}=\mathbf q_i^\top\mathbf k_j/\sqrt{d_k},\\
\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_{j\prime}\exp(s_{ij\prime})},\\
\mathbf o_i=\sum_j\alpha_{ij}\mathbf v_j.
\end{gathered}
$$

Without attention dropout, the weights are nonnegative and sum to one, so **one head's output before output projection** is a convex combination of its values. The opening `[1.5, 1]` example illustrates this. That does not describe the entire Transformer block: dropout, output projection, and residual connections change the result. The weights also depend on the input; this is not a fixed average.

## Why divide by $\sqrt{d_k}$ {#why-divide-by-sqrtd_k}

Start with what scaling changes. Suppose a head has dimension 64 and one query gives dot-product scores `[8, −8]` for two keys:

| Treatment | Input to softmax | Weights on the two positions |
| --- | --- | --- |
| No scaling | `[8, −8]` | About `[0.9999999, 0.0000001]` |
| Divide by $\sqrt{64}=8$ | `[1, −1]` | About `[0.881, 0.119]` |
| Subtract the maximum only | `[0, −16]` | Same as the first row |

Without scaling, almost all weight goes to the first position. After scaling, the second still contributes. **Uniform weights are not the goal. We want to avoid making attention extremely sharp simply by increasing the head dimension.**

Dividing by a positive constant changes the gaps between scores and therefore the weights. Subtracting a common constant preserves the gaps; it makes exponentiation safer without changing the mathematical result. Even `[1000, 1000]` should give `[0.5, 0.5]`. Large absolute values alone do not imply saturation.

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

Use the **head dimension $d_k$**, not the full model width $d_\text{model}$. If a model also uses QK normalization or a learned temperature, follow its actual formula. Scaling addresses one source of trouble; it does not guarantee stable training.

### Writing backward: the other position matters too {#softmax-backward}

Take two equal attention weights, $\alpha=(0.5,0.5)$, and let the loss be the first weight. Raising the first score increases the loss. Raising the second steals weight from the first and lowers the loss. The score gradients are therefore $(0.25,-0.25)$, not $(0.25,0)$.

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

## Why use multiple heads: the goal is not more dimensions {#why-use-multiple-heads-the-goal-is-not-more-dimensions}

$$
\begin{gathered}
\text{head}_i=\\
\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V),\\
\operatorname{MultiHead}=\\
\operatorname{Concat}(\text{head}_1,\ldots,\text{head}_h)W^O.
\end{gathered}
$$

One head uses one set of attention weights for all value channels. Splitting a fixed width into $h$ heads gives several such relations at similar projection and matmul cost, although storing separate attention matrices and executing kernels can add overhead. The three points below explain the tradeoff.

### 1. The core of multi-head: multiple sets of attention relations {#1-the-core-of-multi-head-multiple-sets-of-attention-relations}

Suppose $d_{\text{model}}=512$. One full-width attention head computes

$$
\begin{gathered}
A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{512}}\right)\\
O=AV.
\end{gathered}
$$

The key limitation is not that “512 dimensions are not enough”. It is that every
value channel shares the same attention matrix $A$. To resolve “she” in “Xiao Ming
gave the book to Xiao Hong because she loves reading”, the model may need to track
coreference, syntactic dependency, semantic role, and local adjacency at the same
time; a single head must compress all of these relations into one distribution.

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

The model therefore obtains $A_1,\ldots,A_h$: several ways to read the sequence.
Some heads may lean toward coreference, others toward locality or syntax, but those
jobs are not assigned by hand and can overlap. The more precise conclusion is that
**different features can use different attention weights instead of all sharing one
distribution.**

### 2. Splitting dimensions controls the budget {#2-splitting-dimensions-controls-the-budget}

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

### 3. Expressivity is not a generalization guarantee {#3-expressivity-is-not-a-generalization-guarantee}

What multi-head attention increases first is expressivity: it lets several token
relations, matching functions, and contextual summaries coexist. Better
representations sometimes improve performance on unseen data, but “it uses multiple
heads” does not by itself imply better generalization.

With too many heads, each head may become too narrow, several heads may duplicate
one another, parameters may be used inefficiently, and the model may even overfit.
In practice some heads can often be pruned with almost no loss in quality.
Therefore:

**Multi-head attention provides several attention relations at similar cost while keeping the total width unchanged.**

“Different representation subspaces” also needs care. Independent parameters let heads
learn different matching functions. They do not guarantee that, for an ambiguous word
such as “apple,” one head handles the company and another handles the fruit. Those roles
are neither assigned in advance nor necessarily interpretable. A claim that a head performs
a particular function needs a causal test, such as patching specific heads on the IOI task;
see [circuits](../../11-frontier/interpretability/circuits.en.md).

## What changes when you switch attention variants? {#compare-heads}

Keep the input fixed: one decoder layer has read four tokens and is about to read a fifth. It has eight query heads; each key and each value is 64 elements wide. Change only which heads share K/V. How much does one more token add to the cache?

| Layout | Where do the eight query heads get their K/V? | New cache elements per token |
| --- | --- | ---: |
| MHA | Each head gets its own pair | 8 × 2 × 64 = 1,024 |
| Grouped-query attention (GQA) | Four heads share a pair; two pairs in all | 2 × 2 × 64 = 256 |
| Multi-query attention (MQA) | All eight share one pair | 1 × 2 × 64 = 128 |

Those are **elements in one layer for one sequence**, not bytes or total GPU memory. Sharing keys and values doesn't force two queries to agree: one head can still put most of its weight on the first token and another on the fourth. [GQA paper](https://aclanthology.org/2023.emnlp-main.298/)

Now change a different rule. With a three-token **sliding window** that includes the current token, position five can read positions three, four and five. That changes *which tokens are visible*. [FlashAttention](https://arxiv.org/abs/2205.14135) instead changes how the computation is tiled to reduce memory traffic; it doesn't impose a shorter window. These choices can be combined. Try changing the head counts in the [Transformer Lab](../transformer-lab.en.md#tx-kv-heads), or follow [one attention implementation from MHA to GQA and MLA](../../learn/ml-exercises/attention-ladder.en.md).

## The six places a from-scratch implementation goes wrong {#the-six-places-a-from-scratch-implementation-goes-wrong}

Check these six details before trying to diagnose a mistake from the final loss:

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

## Experiment: check the handwritten version against the library {#experiment-verify-three-equivalent-implementations}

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

The earlier mask was square: five queries against five keys. Now suppose positions 0, 1, and 2 are cached, and we append positions 3 and 4 together. Only two queries are new, but they need access to five keys.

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

<details class="interview" markdown="1">
<summary>How many parameters does multi-head attention have?</summary>

Four $d_\text{model} \times d_\text{model}$ matrices, so $4d^2$ (without biases) — **independent of the number of heads**. Splitting into heads only regroups the same parameters.

</details>

<details class="interview" markdown="1">
<summary>What is the time and memory complexity?</summary>

For batch size B and model width d, time including projections is $O(BTd^2+BT^2d)$; explicitly storing the per-head attention matrices takes $O(BhT^2)$ space. FlashAttention uses tiling to avoid writing those full matrices to GPU memory. It does not remove dense attention's quadratic compute, nor the storage for other activations, KV, and parameters.

</details>

<details class="interview" markdown="1">
<summary>Why do Q and K use two different matrices? Can they be shared?</summary>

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
<summary>Why must the mask be added before the softmax? Would filling with 0 work?</summary>

Adding zero to a blocked logit does not mask it. Setting it to zero still leaves an unnormalized weight of $e^0=1$. Setting it to $-\infty$ before softmax removes it from the denominator. Zeroing weights after softmax and renormalizing is mathematically equivalent on a nonempty allowed support, but zeroing alone is not, and numerical stability is harder to handle.

</details>

## Self-check {#self-check}

<div class="taste-check">
  <strong>If you really understand this, you should be able to explain:</strong>
  <ol>
    <li>Write scaled dot-product attention without looking at code, then use two scores to compare masking first with only zeroing weights after softmax.</li>
    <li>Why is the divisor $\sqrt{d_\text{head}}$ rather than $\sqrt{d_\text{model}}$? What happens without it?</li>
    <li>How do the results of <code>view(B,T,H,dh).transpose(1,2)</code> and <code>view(B,H,T,dh)</code> differ? Why does the latter raise no error yet get everything wrong?</li>
    <li>By what factor does multi-head attention multiply the parameter count?</li>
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
