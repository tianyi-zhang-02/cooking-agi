# RoPE and long context: fitting the input is not understanding it

[中文](position-and-context.md) · **English**

> Last reviewed: 2026-10 · Prerequisite: [multi-head attention](../core/multi-head-attention.en.md)

<span id="two-doors" data-language-landmark></span>The mail carrier knows every house on a lane that used to end at No. 8. Now the numbers go all the way to 128. On the first delivery to No. 10, the carrier stops at No. 8 to ask for directions. **“Two doors farther down. Same walk as from No. 3 to No. 5.”**

![A row of doors numbered in order: 3 to 5 and 8 to 10 are both two doors; the first 8 are on the usual round, while 9 to 128 are new and never walked, with a letter and a question mark in the middle](../assets/scene-door-numbers.en.svg)

Different addresses, same walk: $5-3=2$ and $10-8=2$. Now suppose the letter needs forwarding. Somewhere in a thick delivery log there’s a note about where to leave it. Counting doors won’t help you find that note.

That distinction matters when we extend a model’s context window from 8K to 128K. First, how does attention tell how far apart two tokens are? Then, even if the entire log fits, **can the model find the forwarding instructions and use them?**

A common way to encode absolute position is to add a position vector to each input. Rotary position embeddings (RoPE) instead rotate the query and key just before attention takes their dot product. Each rotation depends on a particular address. How do we end up with just the difference between addresses?

## Start with a two-dimensional rotation

<!-- path:step -->

<span id="rotation-example" data-language-landmark></span>Picture a vector as an arrow starting at the origin. Turn it counterclockwise by $\phi$ and its length stays the same. This matrix gives its new coordinates:

$$
R(\phi)=
\begin{bmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{bmatrix}.
$$

Let each step turn the arrow by $\theta$. The query at $p$ becomes $R(p\theta)q$ and the key at $r$ becomes $R(r\theta)k$.

Here’s where the subtraction comes from. The dot product transposes the matrix on the left. For a rotation, transposing reverses the turn: $R(p\theta)^\top=R(-p\theta)$. Turn by $r\theta$, then back by $p\theta$, and the angles add:

$$
(R(p\theta)q)^\top R(r\theta)k
=q^\top R((r-p)\theta)k.
$$

RoPE encodes relative position through the difference between the query and key rotation angles. Shift both positions by ten steps and both arrows turn by the same extra amount, leaving the angle between them unchanged.

In the picture we walk from No. 3 to No. 5. For causal attention, **stand at No. 5 and look back at No. 3**. The offset is $r-p=3-5=-2$. Looking back from No. 10 to No. 8 gives $8-10=-2$ too. The minus sign tells us which way we’re looking.

Both pairs give $q^\top R(-2\theta)k$. That assumes the same $q,k$ before rotation. Moving a sentence into a different paragraph can change its hidden states, so the model needn’t give it the same scores.

<!-- path:result -->

Start with two arrows pointing right, $q=k=[1,0]$. Pick a quarter turn per step, $\theta=\pi/2$, to make the arithmetic easy. Looking back from 1 to 0 puts the arrows at right angles, so the dot product is zero. From 4 to 3 it’s still zero.

Both pairs of houses are two steps apart. A turn of $-2\times\pi/2=-\pi$ points the second arrow left: $[1,0]\cdot[-1,0]=-1$.

We picked that angle for the example. Try looking back six steps instead of two. One extra full turn puts the arrow right back where it was.

## Why use multiple frequencies?

<!-- path:step -->

That pair of coordinates can’t tell two steps from six. Give a second arrow a slower turn and it can still be partway around when the first one repeats. RoPE groups the coordinates it rotates in each head into pairs, each with its own frequency. A common choice is

$$
\theta_j=b^{-2j/d},\quad j=0,\ldots,d/2-1.
$$

Here $d$ counts the rotated dimensions and $b$ is the base. With $d=4,b=10000$, the first pair turns by 1 radian per step and the second by just $10000^{-1/2}=0.01$. Over the same ten steps, one turns through 10 radians and the other through 0.1.

[RoFormer](https://arxiv.org/abs/2104.09864) describes the construction. To reproduce a checkpoint, check how many dimensions rotate, how the frequencies are defined, and where positions start when using a cache. There’s one more easy mistake: **which two coordinates make a pair?** Get it wrong and every tensor can still have the right shape.

### Adjacent pairs or split halves? {#rotary-layout}

The difference is easy to see in a four-dimensional head:

| Layout | First pair / second pair |
| --- | --- |
| Interleaved | `(x0,x1)` / `(x2,x3)` |
| Split-half | `(x0,x2)` / `(x1,x3)` |

Reordering an interleaved vector `[x0,x1,x2,x3]` to `[x0,x2,x1,x3]` lets a split-half implementation express the same rotation. **The Q/K projection weights must match that permutation.** Replacing only the rotation function is insufficient, and the permutation must stay within each head.

Take `q=[1,2,3,4]` at position 1 and `k=[4,3,2,1]` at position 0, with frequencies `[1,0.01]`. Switching layouts without reordering changes the dot product from about 11.1452 to 6.8878. Both layouts still satisfy the relative-position identity, so a test that only checks equal relative distances will miss this checkpoint mismatch.

For example, the pinned [Meta Llama 3 implementation](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L65-L75) pairs adjacent channels. The [Transformers v4.44.2 converter](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/convert_llama_weights_to_hf.py#L148-L150) permutes Q/K weights for its split-half layout. This site's [`apply_rope`](../code/model.py) uses the latter. Check whether the weights have already been converted before loading them.

The code below tests the rotation identity on its own, without a causal mask. It compares $(2,5)$ with $(9,12)$, both with $r-p=3$. To catch a layout error, also compare against the original implementation using the same weights.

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

When No. 10 looks back at No. 8, the addresses are new but the two-step gap is familiar. **Now look back from No. 128 to No. 3.** A model trained on sequences of length eight has never seen a gap of 125.

We can calculate the angle just fine. Will the scoring rule the model learned still work at that distance? Some coordinate pairs may have wrapped around many times and look much as they did at a short distance. Others can still tell the two apart. A single frequency completing a full turn doesn’t settle the question.

> House numbers never repeat on this lane, but rotations do. And where a mail carrier looks for one address at a time, attention scores all visible positions and normalizes them together. Extending the window from 8K to 128K can add many more plausible but wrong addresses.

A conspicuous keyword at the end of a document makes for a very forgiving test. Try moving the evidence to the middle, adding lookalike entries, or separating two clues that only make sense together. We’ll do that with the delivery log at the end.

## Interpolation, frequency scaling, and continued training

<!-- path:step -->

Position interpolation replaces $p$ with $p/s$. For a fourfold extension, take $s=4$. Nos. 8 and 10 now sit at $8/4=2$ and $10/4=2.5$. A gap of two has shrunk to half a step. That brings distant positions back into familiar territory, but even next-door neighbors are now only 0.25 steps apart. Their angles shrink accordingly.

| Method | What changes | What is not guaranteed |
| --- | --- | --- |
| Directly use larger positions | Input range | Stable behavior at unfamiliar distances |
| Position interpolation | Positions compressed into a smaller range | Unchanged local relationships |
| Frequency-dependent methods such as YaRN | Different frequency-band adjustments and associated attention scaling | Equivalence to an arbitrary base change |
| Long-context continued training | Adaptation to new lengths and position settings | Free compute or preserved short-input quality |

[Position Interpolation](https://arxiv.org/abs/2306.15595) and [YaRN](https://arxiv.org/abs/2309.00071) take different approaches to that tradeoff. On a new model, test whether nearby words in short sentences are still easy to distinguish as well as whether longer inputs work.

## YaRN: which frequencies should change?

<!-- path:step -->

Dividing each position by four is equivalent to dividing every frequency by four. But why slow down the fast turns that help distinguish neighbors? YaRN changes some frequencies more than others. Each pair of coordinates still uses the same frequency across tokens.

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

In the middle row, 2.5 turns is halfway between 1 and 4, so $\gamma=0.5$. The multiplier is $0.5/4+0.5=0.625$. Real implementations may blend over dimension indices and round the boundaries. Check the original training length and checkpoint settings before using this toy calculation in model code.

YaRN also adjusts the scale of attention scores. Multiply Q and K by $a$ each and their dot product grows by a factor of $a^2$. For example, softmax takes `[0,1]` to about `[0.269,0.731]`. Double the scores and you get `[0.119,0.881]`: the second position gets more weight. That changes which parts of the context the model reads. Sampling temperature acts later, on the distribution over the next token.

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

The table measures how far back we look: local query position minus local key position. A look back of one step counts as $+1$ here and as $r-p=-1$ in the rotation formula above. Once the query position hits the cap at $c-1$, we lose some distance information for the far end of the previous chunk and for earlier chunks.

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

Hold the model and batch size fixed. Going from 8K to 128K makes the sequence 16 times as long. An ordinary KV cache stores keys and values per position, so it takes roughly 16 times the space.

What about attention scores during prefill? With dense causal attention, the first position can see one position, the second can see two, and so on. That gives $1+2+\cdots+L=L(L+1)/2$ pairs. Multiply length by 16 and the pair count grows by roughly $16^2=256$.

That doesn’t predict a 256-fold increase in runtime. FFNs, kernel implementations, parallelism, and memory access all affect the time you actually measure.

For a single address lookup, retrieving a few entries from the log first can save a lot of work. But if you need two entries, retrieval might miss one. A summary might leave out a house number. Either way, a crucial part of the answer never reaches the model.

## A useful long-context test

<!-- path:step -->

<span id="forwarding-address" data-language-landmark></span>Put two entries in the delivery log, dozens of pages apart:

1. “Lin moved from No. 5 to No. 64.”
2. “Leave mail for No. 64 with the neighbors at No. 10.”

Ask “Where does Lin live?” The first entry alone gives you **No. 64**. Then ask “Where should I leave Lin’s letter?” The answer is **No. 10**. Ask for both supporting entries. If it answers 64 again, ask whether it found the delivery instructions.

Hold the model version, RoPE settings, tokenizer, and decoding settings fixed. Move the first entry between the beginning, middle, and end. Then add similar entries for other residents. Change one thing at a time so you can tell what tripped the model up.

Track accuracy and whether the cited entries support the answer. Also record time to first token (TTFT), peak memory, and any drop in short-input performance. Check that logits with and without the cache agree within tolerance, especially around padding, position offsets, and masks for multi-token decoding.

You can now tell three outcomes apart: fitting the whole log, finding a distant address, and getting the letter to the right door.

What if a model does not use explicit positional encoding? Continue with [NoPE and sequence order](nope-and-order.en.md). It starts with a reordering example, then covers the causal mask, recurrent state, and Kimi K3's hybrid design.
