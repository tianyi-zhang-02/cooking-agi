# RoPE and long context: fitting the input is not understanding it

[中文](position-and-context.md) · **English**

> Last reviewed: 2026-10 · Prerequisite: [multi-head attention](../core/multi-head-attention.en.md)

Along a lane, the houses are numbered in a single row. Two doors past number 3 is number 5, and two doors past number 8 is number 10: subtract the numbers and you know how far to walk. The lane used to have 8 houses, and the mail carrier knows them by heart. This year it was extended, and the numbers now run all the way to 128. **The numbers are up, but does the mail carrier know the way?**

![A row of doors numbered in order: 3 to 5 and 8 to 10 are both two doors; the first 8 are on the usual round, while 9 to 128 are new and never walked, with a letter and a question mark in the middle](../assets/scene-door-numbers.en.svg)

Not necessarily. Counting doors works the same in the new part as in the old. But the mail carrier has never walked past those hundred-odd new houses, and whether a letter for the middle of the lane arrives is something you only learn by sending one.

Long context works the same way. Changing a context-length setting from 8K to 128K without crashing establishes that the program can accommodate those positions. **Whether the model learned such distances or retrieves evidence from the middle requires separate tests.**

Absolute position embeddings typically add a position vector to each input. RoPE rotates queries and keys before the attention dot product. Hold the content vectors fixed and move the pair from positions 3 and 5 to positions 8 and 10. The gap stays at two, so the positional contribution to the dot product stays the same.

## Start with a two-dimensional rotation

<!-- path:step -->

The rotation matrix is

$$
R(\phi)=
\begin{bmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{bmatrix}.
$$

A query at position $p$ becomes $R(p\theta)q$ and a key at $r$ becomes $R(r\theta)k$. Therefore

$$
(R(p\theta)q)^\top R(r\theta)k
=q^\top R((r-p)\theta)k.
$$

RoPE encodes relative position through the difference between two rotation angles. Shift both positions by ten and both angles increase by the same amount, so the dot product stays the same for fixed $q,k$. The model's hidden states still depend on context, so this doesn't make the whole model translation invariant.

<!-- path:result -->

For illustration, take $\theta=\pi/2$ and $q=k=[1,0]$. Positions 0 and 1 have dot product zero; positions 3 and 4 also give zero. A separation of two gives -1.

Rotation preserves individual norms while changing their relative orientation. This is not a real model's frequency configuration.

## Why use multiple frequencies?

<!-- path:step -->

Split the head into two-dimensional pairs with different frequencies. A common base form is

$$
\theta_j=b^{-2j/d},\quad j=0,\ldots,d/2-1.
$$

Here $d$ is the rotated dimension and $b$ the base. With $d=4,b=10000$, the two frequencies are 1 and 0.01. A distance of ten creates angle differences of 10 and 0.1 radians. Different frequencies expose different scales of positional variation.

[RoFormer](https://arxiv.org/abs/2104.09864) develops rotary position embeddings. Implementations must also match pair layout, partial versus full rotation, frequency conventions, and cache position offsets. A layout mismatch can preserve shapes while breaking checkpoint semantics.

### Adjacent pairs or split halves? {#rotary-layout}

The difference is easy to see in a four-dimensional head:

| Layout | First pair / second pair |
| --- | --- |
| Interleaved | `(x0,x1)` / `(x2,x3)` |
| Split-half | `(x0,x2)` / `(x1,x3)` |

Reordering an interleaved vector `[x0,x1,x2,x3]` to `[x0,x2,x1,x3]` lets a split-half implementation express the same rotation. **The Q/K projection weights must match that permutation.** Replacing only the rotation function is insufficient, and the permutation must stay within each head.

Take `q=[1,2,3,4]` at position 1 and `k=[4,3,2,1]` at position 0, with frequencies `[1,0.01]`. Switching layouts without reordering changes the dot product from about 11.1452 to 6.8878. Both layouts still satisfy the relative-position identity, so a test that only checks equal relative distances will miss this checkpoint mismatch.

“The Llama convention” is not specific enough: the pinned [Meta Llama 3 implementation](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L65-L75) pairs adjacent channels. The [Transformers v4.44.2 converter](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/convert_llama_weights_to_hf.py#L148-L150) permutes Q/K weights for its split-half layout. This site's [`apply_rope`](../code/model.py) uses the latter; that does not make raw checkpoints interchangeable without conversion.

```python
import math

def rotate_pair(vector, angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return [cosine * vector[0] - sine * vector[1],
            sine * vector[0] + cosine * vector[1]]

def dot(left, right):
    return sum(first * second for first, second in zip(left, right))

query, key = [1.0, 2.0], [3.0, -1.0]
frequency = 0.2
original = dot(rotate_pair(query, 2 * frequency), rotate_pair(key, 5 * frequency))
shifted = dot(rotate_pair(query, 9 * frequency), rotate_pair(key, 12 * frequency))
relative = dot(query, rotate_pair(key, 3 * frequency))
assert math.isclose(original, shifted, abs_tol=1e-12)
assert math.isclose(original, relative, abs_tol=1e-12)
```

## Why can extrapolation fail?

<!-- path:step -->

Short-distance training does not establish reliable behavior at every larger distance. Rotations are periodic: different distances can resemble one another in some dimensions. Multiple frequencies and learned representations jointly determine distinguishability.

“RoPE uses relative position, so any length works” is too strong. So is “one frequency completed a rotation, so the model fails.” Computing the formula and generalizing learned behavior are different claims.

> The lane analogy covers exactly those two claims. House numbers correspond to positions: 3 to 5 and 8 to 10 both differ by 2, just as the rotation angle depends only on $r-p$. Extending the lane from 8 houses to 128 corresponds to raising the context length from 8K to 128K, and the familiar stretch to the lengths seen in training. It leaves out two things. House numbers only go up and never repeat, but rotations come back around, so different distances can look alike in some dimensions. And a mail carrier visits one house at a time, while attention scores every visible position at once, so more positions also mean more distractors.

Test evidence position, distractors, and dependency span as well as total length. A conspicuous keyword near the end is a weak test of whole-document integration.

## Interpolation, frequency scaling, and continued training

<!-- path:step -->

Simple position interpolation replaces $p$ with $p/s$. For a fourfold extension, $s=4$ keeps the expanded positions within the range seen during training. Adjacent positions are now separated by 0.25, so the angular separation between them is also reduced.

| Method | What changes | What is not guaranteed |
| --- | --- | --- |
| Directly use larger positions | Input range | Stable behavior at unfamiliar distances |
| Position interpolation | Positions compressed into a smaller range | Unchanged local relationships |
| Frequency-dependent methods such as YaRN | Different frequency-band adjustments and associated attention scaling | Equivalence to an arbitrary base change |
| Long-context continued training | Adaptation to new lengths and position settings | Free compute or preserved short-input quality |

[Position Interpolation](https://arxiv.org/abs/2306.15595) and [YaRN](https://arxiv.org/abs/2309.00071) describe concrete schemes. We are comparing design purposes, not promising their reported gains for another model.

## YaRN: which frequencies should change?

<!-- path:step -->

For a fourfold extension, dividing every frequency by four is simple, but also changes high-frequency local relationships. YaRN uses frequency-dependent adjustments rather than learning a new frequency set for every token.

A useful reference is the number of rotations within the original training length $L$:

$$
r_j=\frac{L\theta_j}{2\pi},\qquad
\theta'_j=\left(\frac{1-\gamma_j}{s}+\gamma_j\right)\theta_j.
$$

$s$ is the extension factor; $\gamma_j$ transitions from zero to one with $r_j$. Low frequencies favor interpolation; high frequencies favor keeping the original rate. **Frequency refers to different two-dimensional components, not earlier or later tokens.** Each token uses all those components.

For simple arithmetic, choose $s=4$, set $\gamma=0$ below one rotation and 1 above four, and interpolate linearly in between. These are teaching parameters, not checkpoint settings.

| Rotations $r$ in the original window | $\gamma$ | New / original frequency | Effect |
| --- | --- | --- | --- |
| 0.5 | 0 | 0.25 | Interpolate, rotating more slowly |
| 2.5 | 0.5 | 0.625 | Blend the two ends |
| 8 | 1 | 1 | Preserve the frequency |

```python
def yarn_frequency_multiplier(rotations, scale=4.0, low=1.0, high=4.0):
    if rotations < 0 or scale < 1 or not 0 <= low < high:
        raise ValueError("Invalid scaling configuration")
    blend = min(1.0, max(0.0, (rotations - low) / (high - low)))
    return (1 - blend) / scale + blend

assert yarn_frequency_multiplier(0.5) == 0.25
assert yarn_frequency_multiplier(2.5) == 0.625
assert yarn_frequency_multiplier(8.0) == 1.0
assert yarn_frequency_multiplier(2.5, scale=1.0) == 1.0
```

This illustrates the frequency blend. Implementations may express the transition in dimension indices, with rounding and checkpoint-specific choices. It is not drop-in model code.

YaRN also adjusts attention scaling. Multiplying both Q and K by $a$ multiplies their dot product by $a^2$, changing softmax sharpness. Scores `[0,1]` give probabilities near `[0.269,0.731]`; doubling scores gives `[0.119,0.881]`. This acts inside attention, not at output-token sampling temperature.

Check frequency rules, attention scaling, training length, and cache behavior together. A `rope_theta` setting alone does not specify the full extension method.

### Two implementation details: scaling and caches

[YaRN §3.4](https://arxiv.org/html/2309.00071v2#S3.SS4) uses $a=1+0.1\ln s$ in its Llama experiments, multiplying Q and K amplitudes by $a$, hence logits by $a^2$. At $s=4$ that is about 1.2965; at $s=1$ it is 1. This is an empirical setting, not a universal constant for every newer model.

The derivation is $(aQ)(aK)^\top=a^2QK^\top$. Scaling only rotary dimensions does not scale the **entire dot product** by $a^2$. For $Q=K=[2,3]$, the original dot product is 13; doubling both dimensions gives 52, while doubling only the second gives 40. Check placement when adapting partial RoPE or MLA.

The [authors' pinned implementation](https://github.com/jquesnelle/yarn/blob/995db5b575e75230b3384d658f8b944c9662f775/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py) uses dimension-index transition boundaries and rounding. The continuous explanation, teaching function, and a checkpoint's implementation are not interchangeable without checking.

### Can you change frequencies halfway through generation? {#dynamic-rope-cache}

Historical keys rotated with old frequencies and a new query rotated with new frequencies no longer follow one position rule. Inverting the old rotation and applying the new one repairs the keys' phases at that layer. **It does not generally reproduce a fresh prefill of the whole prefix.**

The next layer explains why. Changing first-layer attention can change the historical tokens' hidden states. The second layer projects both K and V from those states. Rerotating K does not recompute their content, and it does not update V at all.

Consider a simplified weighted sum: first-layer values `[0,10]` with weights `[0.2,0.8]` give 8. If new frequencies change those weights to `[0.5,0.5]`, the result is 5. Even an identity value projection in the next layer would need a cached value of 5, not 8. This illustration omits residuals, Norm, and FFN; its point is that an unrotated V can still depend on RoPE in earlier layers.

| Approach | What it preserves | Cost or limitation |
| --- | --- | --- |
| Fix frequencies for the request | K/Q and layer states use one rule | Choose the rule when the request starts |
| Prefill the entire prefix again after a change | Recomputes K/V at every layer | Pays for another prefix computation |
| Rerotate historical K only | Repairs K's rotational phase | Deeper K/V content remains stale; generally approximate |

For a full-prefill comparison, use the same new rule from the beginning of the reference run, then compare decoding across the scale-change boundary. Measure an approximation's error rather than accepting matching shapes as proof of correctness. Keep weights fixed, disable dropout, and allow the appropriate dtype's rounding error.

## DCA: what happens across a chunk boundary?

<!-- path:optional -->

[Dual Chunk Attention](https://arxiv.org/abs/2402.17463) distinguishes positions within the same chunk, the previous chunk, and more distant chunks instead of uniformly compressing every position. This is the paper's scheme, not a claim that all 2026 long-context models use it.

Let the original window be $c$, chunk size $s<c$, query position $i$, and visible key position $j\le i$. Keys use $j\bmod s$; the query position depends on the relationship:

| Relationship | Local query position | Intended preservation |
| --- | --- | --- |
| Same chunk | $i\bmod s$ | Within-chunk distances |
| Previous chunk | $\min(s+i\bmod s,c-1)$ | Continuity near the boundary |
| Earlier chunk | $c-1$ | Avoiding unfamiliar large position differences |

Subtract the local key position to obtain the RoPE distance. Clamping to $c-1$ loses fine-grained separation for more distant positions in the previous chunk and for earlier chunks. DCA does not preserve exact distances indefinitely.

Take $c=8,s=5$. Position 5 attending to 4 should see distance 1. Resetting both positions modulo the chunk size gives $0-4=-4$. The adjacent-chunk rule gives $5-4=1$. Later, position 8 attending to 4 gets $7-4=3$, not the true distance 4: restricting the position range has a cost.

```python
def dca_distance(query_position, key_position, window=8, chunk=5):
    values = (query_position, key_position, window, chunk)
    if any(type(value) is not int for value in values):
        raise ValueError("Expected integer positions and sizes")
    if not 0 <= key_position <= query_position or not 0 < chunk < window:
        raise ValueError("Expected causal positions and chunk < window")
    gap = query_position // chunk - key_position // chunk
    if gap == 0:
        query_local = query_position % chunk
    elif gap == 1:
        query_local = min(chunk + query_position % chunk, window - 1)
    else:
        query_local = window - 1
    return query_local - key_position % chunk

assert dca_distance(4, 3) == 1
assert dca_distance(5, 4) == 1
assert dca_distance(6, 4) == 2
assert dca_distance(8, 4) == 3
assert dca_distance(10, 0) == 7
```

This tests one query–key distance, not a DCA kernel. A full implementation must **globally normalize** the regions rather than average locally normalized chunk outputs. The [batched-merge example](attention-residuals.en.md#batched-merge) shows why averaging goes wrong (the correct output is 3, the average gives 2); merging keeps each chunk's maximum and exponential sum, as in [online softmax](attention-kernels.en.md#online-output).

DCA is not restricted to reading a few chunks: it can still read the entire history and does not automatically remove quadratic dense-attention computation. Test evidence crossing chunk boundaries, padding, cached/uncached logits, and actual long-document tasks. Running without additional training does not guarantee unchanged quality on every checkpoint. The [authors' implementation](https://github.com/HKUNLP/ChunkLlama) shows concrete integration.

## Position handling does not remove compute costs

<!-- path:step -->

<!-- path:result -->

At fixed model and batch size, moving from 8K to 128K multiplies length by 16. Ordinary KV storage grows roughly 16-fold; dense prefill attention pair counts grow roughly 256-fold.

Runtime need not follow those exact ratios because FFNs, kernels, parallelism, and memory access also matter.

Access to a long context does not mean every task should include all available text. Retrieval is cheaper but can omit jointly necessary evidence; summarization is shorter but can lose details. The choice depends on the task.

## A useful long-context test

<!-- path:step -->

Fix model version, RoPE configuration, tokenizer, and decoding. Move the same evidence between beginning, middle, and end, add similar distractors, and include questions requiring two separated pieces of evidence.

Report correctness, citation support, TTFT, peak memory, and short-input regressions. Cached and uncached logits should also agree within tolerance, especially around padding, position offsets, and multi-token decode masks.

Then distinguish increased input capacity, usable retrieval distance, and genuine long-document task ability.

What if a model does not use explicit positional encoding? Continue with [NoPE and sequence order](nope-and-order.en.md). It starts with a reordering example, then covers the causal mask, recurrent state, and Kimi K3's hybrid design.
