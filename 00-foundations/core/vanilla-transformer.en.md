# Vanilla Transformer

[中文](vanilla-transformer.md) · **English**

> Reading time: ~15 min · Last reviewed: 2026-10

A postcard has come for your grandmother. It's in English, she reads only German, so she's asked you to translate. The first line is “The spring here is lovely.” You've just written *Hier ist*, “here is,” when your pen stops. **Which spring: the season, or a hot spring?**

![On the left, the finished postcard: “The spring here is lovely. I soak in it every night. I love you.” On the right, the translation, which has got as far as “Hier ist”; the next word is a question mark, with two guesses beside it, “season?” and “hot spring?”, and an arrow leads from there back to the card's second line](../assets/scene-postcard.en.svg)

The next line settles it: “I soak in it every night.” Nobody soaks in a season. Everything on the card is already written, so you can read it back and forth as often as you like. Your translation is blank from here on, and all you have to build on is what you've put down so far. For every new word, your eyes go back to the card. **The original can be read all at once. The translation gets written one word at a time.**

The original Transformer splits translation the same way. An encoder can read the entire source sentence at once. A decoder predicting the next word cannot look ahead at the unwritten translation. The two conditions get different attention paths and masks. Following one sentence through the encoder and decoder gives each block a concrete role. **The original Transformer moves information between positions with attention and transforms each position with an FFN; the encoder and decoder differ mainly in their masks and in where attention reads from.**

## Move information, then transform it {#move-information-then-transform-it}

To read the architecture diagram, start with two operations in each layer:
**attention reads information from other positions; the FFN transforms that
information at the current position.** The original architecture remains an
encoder–decoder, but removes recurrence entirely.

## A layer has only two jobs {#a-layer-has-only-two-jobs}

1. **Attention mixing** exchanges information across token positions.
2. **Channel mixing / FFN** transforms each token's channels independently.

Residual connections and normalization accompany each operation. Stacking layers
repeats cross-position information exchange and position-wise feature transformation.
Understanding these two computations first makes each module's role in the full
diagram easier to follow.

## The three attention sites ask different questions {#the-three-attention-sites-ask-different-questions}

| Site | Query | Key / Value | Mask | Role |
| --- | --- | --- | --- | --- |
| encoder self-attention | source | source | padding | understand the input bidirectionally |
| decoder self-attention | target prefix | target prefix | causal + padding | see only tokens that were already generated |
| decoder cross-attention | decoder state | encoder states | source padding | fetch the evidence needed right now from the input |

All three use the same scaled dot-product attention:

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V$$

$M$ is the mask: it adds 0 at allowed positions and $-\infty$ at forbidden positions.

Padding and a padding mask are different operations. For input lengths 3 and 5, a collator can pad both to 5; the mask then excludes the first input's two placeholder keys. The mask does not add tokens, and the batch need not use the model's maximum length.

For valid decoder self-attention queries, a key must be both non-padding and not in the future. With query rows and key columns, the **strictly upper triangle** is blocked; the diagonal stays visible because the current input predicts the next token. Cross-attention can read the full source sentence, not just a source prefix matching the translation position. These are the original architecture's rules; packing and local attention can impose further restrictions. [Transformer §3.2.3](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS3)

> Reading the card's two lines against each other, until “spring” turns out to be a hot spring, is encoder self-attention. Looking back at the *Hier ist* you've already written is decoder self-attention. Going back to the card for the next word is cross-attention.
>
> You can go back and fix a word you got wrong; a decoder that is generating doesn't revise the words it has already written. Training differs in one more way: the correct translation is there from the start, and only the mask makes the rest of it look unwritten.

<div class="encoder-lab" data-encoder-lab="attention" data-lang="en" id="attention-lab" markdown="1">

**Which positions can this query read?**

Translate `I like tea` → `ich mag Tee`. Decoder inputs are `[BOS], ich, mag`; the targets are `ich, mag, Tee`.

| Site and query | Readable keys |
| --- | --- |
| Encoder, at `like` | `I`, `like`, `tea` |
| Decoder self-attention, at `ich` | `[BOS]`, `ich` |
| Cross-attention, at `ich` | source `I`, `like`, `tea` |

Decoder input `ich` predicts `mag`: it may read itself, but not the future input `mag`. Cross-attention reads the already supplied source. Padding keys stay blocked in all three. Enable JavaScript to compare the visibility matrices and select other query rows. The cells show permissions, not learned weights.

</div>

## Why the architecture scales {#why-the-architecture-scales}

- **Parallel training:** $Q/K/V$ for every position are computed at once.
- **Shorter paths:** positions allowed by the mask can communicate through one attention layer.
- **One uniform structure:** self-attention and cross-attention differ only in where
  the tensors come from.

The cost is a $T\times T$ self-attention score matrix, so the time and memory of a
standard implementation grow approximately quadratically with sequence length.

## The missing information: attention does not know order {#the-missing-information-attention-does-not-know-order}

Without positional information or an order-dependent mask, self-attention is permutation-equivariant: reordering inputs reorders outputs. The original Transformer adds fixed sinusoidal positions to scaled token embeddings, with the scale absorbed into E here:

$$z_t = E[x_t] + PE_t$$

This describes attention without order constraints, not a causal decoder with no sense of earlier and later. The causal mask already restricts visibility; positional encoding supplies more explicit position information.

## From token IDs to the next token: the complete path {#from-token-ids-to-the-next-token-the-complete-path}

The card's last line is “I love you.” Use it as a tiny English-to-German example to connect the entire forward path of the 2017
Transformer. The 512-dimensional states, 8 heads, and 2048-dimensional FFN below refer to the paper's **base configuration**, not every original configuration. Look only at shapes first, then at each module's job.

### 1. How the source enters the encoder {#1-how-the-source-enters-the-encoder}

The English sentence first goes through the tokenizer:

```text
[I, love, you] -> [21, 135, 48]
```

A token ID is only an integer index into the vocabulary; it carries no notion of
distance or magnitude. The embedding layer uses these IDs to look up vectors in a
matrix $E$. With source length $S=3$ and the original $d_{\text{model}}=512$:

$$X_{\text{emb}}\in\mathbb{R}^{S\times d_{\text{model}}}
=\mathbb{R}^{3\times512}.$$

The paper actually multiplies the embeddings by $\sqrt{d_{\text{model}}}$ and then
adds a fixed sinusoidal positional encoding:

$$X=\sqrt{d_{\text{model}}}\,X_{\text{emb}}+PE,$$

$$PE(pos,2i)=\sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\qquad
PE(pos,2i+1)=\cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).$$

There is no need to memorize the constants. What to remember is that $PE$ is **added
to the embedding, not concatenated**, so the shape remains $(S,512)$. Every position
receives a unique but regular set of phases, which is what lets the model tell
`I love you` apart from a sentence with the same tokens in a different order. Dropout
is applied after the sum.

### Attention dimensions and edge cases {#attention-dimensions-and-edge-cases}

Take the same three source tokens and look at one of the encoder's eight heads. Each token gets a 64-dimensional query, key and value. A query scores all three keys, so the score matrix is $3\times3$. Each row then mixes three 64-dimensional values into one vector. The output is $3\times64$, not $3\times3$.

Here both lengths are 3. In cross-attention the queries and keys can come from different sequences, so we need two lengths, $L_q$ and $L_{kv}$:

$$Q\in\mathbb R^{L_q\times d_k},\qquad
K\in\mathbb R^{L_{kv}\times d_k},\qquad
V\in\mathbb R^{L_{kv}\times d_v}.$$

Therefore

$$QK^\top\in\mathbb R^{L_q\times L_{kv}},\qquad
\operatorname{softmax}(QK^\top)V\in\mathbb R^{L_q\times d_v}.$$

There are two real shape constraints here. Q and K must both have final dimension
$d_k$ so that their dot product is defined. K and V must both have sequence length
$L_{kv}$, because every key has to correspond to one value that gets read. $d_v$ need
not equal $d_k$; the number of output channels is determined by $d_v$. Setting
$d_k=d_v=64$ per head in the original model was a design choice, not a mathematical
requirement of attention.

The score is divided by $\sqrt{d_k}$, the Q/K matching width, not $d_v$; the variance derivation and the example showing that saturation depends on score differences are in [multi-head attention](multi-head-attention.en.md#why-divide-by-sqrtd_k).

The individual coordinates of $W_Q,W_K,W_V$ have no fixed human meaning, but the
three projections play different roles: Q expresses “what I am looking for,” K
expresses “how I can be matched,” and V expresses “what content is passed on after a
match.” Hence

$$QK^\top=\text{addressing / routing},\qquad V=\text{retrieved content}.$$

Forcing $Q=K$ makes the raw score matrix $QQ^\top$ symmetric: swapping $i$ and $j$ leaves the dot product unchanged. Separate $W_Q,W_K$ let the two directions score differently. Even with symmetric scores, the weights after row-wise softmax need not be symmetric. See the [multi-head attention example](multi-head-attention.en.md#common-interview-questions).

A separate $W_V$ lets the model decide what to read independently of how it found the match.

### 2. What one encoder layer computes {#2-what-one-encoder-layer-computes}

The original model stacks 6 encoder layers with identical structure. Each layer is

```text
X -> multi-head self-attention -> Add & Norm -> FFN -> Add & Norm
```

In self-attention, $Q/K/V$ all come from the current source states, which is why it
is called **self**-attention:

$$Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.$$

The original has $h=8$ heads, so each head has

$$d_k=d_v=\frac{512}{8}=64.$$

For one head, the attention formula from the previous section does four things in
order:

$$S=QK^\top,\qquad
\widetilde S=\frac{S}{\sqrt{d_k}},\qquad
A=\operatorname{softmax}_{\text{key}}(\widetilde S),\qquad
O=AV.$$

$S_{ij}$ is the match score between the query at source position $i$ and the key at
position $j$; softmax is computed along the key dimension of each row. For example,
when some head in some layer updates `love`, it might obtain

$$A_{\text{love}}=[0.4,\ 0.1,\ 0.5],$$

and therefore

$$o_{\text{love}}=0.4v_I+0.1v_{\text{love}}+0.5v_{\text{you}}.$$

These are the read weights of this one head in this one layer. Do not read them as
the model as a whole paying 40% “semantic attention.” Each of the 8 heads has its own
projections; at the end they are concatenated and passed through an output projection:

$$\operatorname{MHA}(X)=
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_8)W^O.$$

The original is **post-norm**. Each sublayer's output goes through dropout first, is
then added to the input through the residual connection, and LayerNorm comes last:

$$H=\operatorname{LN}\big(X+\operatorname{Dropout}(\operatorname{MHA}(X))\big).$$

Each token then passes **independently** through the same set of FFN parameters:

$$\operatorname{FFN}(h)=\operatorname{ReLU}(hW_1+b_1)W_2+b_2,$$

$$512\rightarrow2048\rightarrow512.$$

Attention is responsible for exchanging information between tokens; the FFN does not
cross tokens and only processes the channel information each position has already
collected. The second Add & Norm is

$$Y=\operatorname{LN}\big(H+\operatorname{Dropout}(\operatorname{FFN}(H))\big).$$

Repeating this for 6 layers gives the encoder memory:

$$C=\operatorname{Encoder}(X)\in\mathbb{R}^{S\times512}.$$

### 3. Why the target is shifted right {#3-why-the-target-is-shifted-right}

If the correct translation is

```text
target labels: [ich, liebe, dich, <EOS>]
decoder input: [<BOS>, ich, liebe, dich]
```

the two are offset by one position, which is what lets position $t$ learn to
“predict token $t$ from the tokens before it.” During training the whole correct
target is known and can be fed in parallel in one pass; the causal mask is what
prevents peeking at the future.

The decoder input goes through embedding, positional encoding, and dropout in the
same way. The source embedding, the target embedding, and the output projection
**can be separate as a matter of structure**; the original paper, however, uses a
joint vocabulary and shares the weights of both embeddings and the pre-softmax
projection, while multiplying the embeddings by $\sqrt{d_{\text{model}}}$. So “a
translation model necessarily uses three different sets of weights” is not a fact
about the original Transformer.

### 4. Why one decoder layer has three sublayers {#4-why-one-decoder-layer-has-three-sublayers}

The original also stacks 6 decoder layers; each has one more sublayer than an encoder
layer, the cross-attention:

```text
target states
  -> masked self-attention -> Add & Norm
  -> cross-attention       -> Add & Norm
  -> FFN                   -> Add & Norm
```

The first sublayer is self-attention over the target, but a causal mask is added to
the scores. For 4 positions, the allowed region is the lower triangle:

$$
\begin{bmatrix}
s_{11}&-\infty&-\infty&-\infty\\
s_{21}&s_{22}&-\infty&-\infty\\
s_{31}&s_{32}&s_{33}&-\infty\\
s_{41}&s_{42}&s_{43}&s_{44}
\end{bmatrix}.
$$

Since $e^{-\infty}=0$, masked positions have weight exactly 0 after softmax; position
$i$ can read only target positions 1 through $i$. Write $Y\in\mathbb{R}^{T\times512}$ for the target-side input after embedding, positional encoding, and dropout (not the encoder-layer output $Y$ from step 2). The first sublayer produces

$$H_1=\operatorname{LN}\big(Y+
\operatorname{Dropout}(\operatorname{MaskedMHA}(Y))\big).$$

The second sublayer, cross-attention, is where the decoder first touches the English
source:

$$Q=H_1W_Q,\qquad K=CW_K,\qquad V=CW_V.$$

That is, **Q comes from the decoder, while K/V come from the encoder memory**. With
target length $T$ and source length $S$, the attention weights have shape $(T,S)$ and
need not be square. For example, when preparing to generate “liebe”, the decoder state
can use its query to read the values in the encoder that relate to `love`:

$$H_2=\operatorname{LN}\big(H_1+
\operatorname{Dropout}(\operatorname{CrossAttention}(H_1,C))\big).$$

The third sublayer is the same position-wise FFN as in the encoder:

$$H_3=\operatorname{LN}\big(H_2+
\operatorname{Dropout}(\operatorname{FFN}(H_2))\big).$$

After 6 layers we have

$$D\in\mathbb{R}^{T\times512}.$$

### 5. From decoder states to vocabulary probabilities {#5-from-decoder-states-to-vocabulary-probabilities}

The 512-dimensional vector at each position is projected onto the target vocabulary.
With vocabulary size $V=30{,}000$:

$$Z=DW_{\text{vocab}}+b,\qquad
W_{\text{vocab}}\in\mathbb{R}^{512\times30{,}000},$$

so $Z\in\mathbb{R}^{T\times30{,}000}$. Each row holds that position's **logits** over
all tokens; only softmax turns them into a conditional probability:

$$p(y_t\mid y_{<t},x)=\operatorname{softmax}(Z_t).$$

Training uses cross-entropy; the original paper also applies label smoothing with $\epsilon_{ls}=0.1$ rather than a purely one-hot target.
Inference uses greedy decoding, beam search, or sampling to pick one token, then
feeds it back into the decoder and continues generating. Softmax itself only provides
probabilities; it does not require choosing the argmax.

The whole path compresses into one line:

$$
\text{source IDs}\rightarrow C\rightarrow
\underbrace{p(y_1\mid x),\ p(y_2\mid y_1,x),\ldots}_{
\text{masked self-attention reads the prefix; cross-attention reads the source}}
$$

## Do not conflate the 2017 architecture with a modern decoder-only LLM {#do-not-conflate-the-2017-architecture-with-a-modern-decoder-only-llm}

| | 2017 vanilla | Modern decoder-only |
| --- | --- | --- |
| Body | encoder + decoder | decoder stack only |
| Norm | post-norm LayerNorm | mostly pre-norm RMSNorm |
| Position | sinusoidal | mostly RoPE |
| Attention | MHA | commonly GQA / MQA; also [MLA](../deep-dives/latent-and-sparse-attention.en.md), or [linear attention / recurrent state](../deep-dives/gated-deltanet.en.md) in some layers |
| FFN | ReLU | commonly SwiGLU |
| Prediction context | source + target prefix → next target token | prefix of one token stream → next token |

The original is the best place to learn what each of the three attention sites is
responsible for. The modern version is the best reference for understanding how
today's language models are trained and served.

<details markdown="1">
<summary><b>Deeper</b>: why training can be parallel while generation still cannot</summary>

During training the true target sequence is known, so it can be shifted right as a whole and fed to the decoder in one pass; the causal mask guarantees that position $t$ cannot see the future. During generation, input $t+1$ is exactly the prediction at step $t$, which does not exist yet, so decoding has to proceed step by step.

</details>

## Verify it: run the complete example {#verify-it-run-the-complete-example}

- Quick end-to-end run: [`../code/vanilla_demo.py`](../code/vanilla_demo.py)
- How the parts fit, the RoPE code, and checks for a from-scratch implementation: [The Transformer architecture](../transformer.en.md)
- Attention forward pass without PyTorch: [`../code/sequence_numpy.py`](../code/sequence_numpy.py)

## Self-check {#self-check}

<div class="taste-check">
  <strong>After drawing the architecture diagram, ask yourself:</strong>
  <ol>
    <li>Where do Q/K/V come from in encoder self-attention, decoder self-attention, and cross-attention? <span class="qa-given">Given: Use $n$ source tokens and $m$ target tokens. For one head with queries and keys of width $d_k$, give the shapes of all three score matrices.</span></li>
    <li>Why must Q and K share the same final dimension, while $d_v$ may differ? <span class="qa-given">Given: One cross-attention head has $m$ queries and $n$ key–value pairs. Keys have width $d_k$ and values width $d_v$. Give the shapes of the score matrix and output.</span></li>
    <li>Why divide by $\sqrt{d_k}$? What happens to softmax and the gradients without the scaling? <span class="qa-given">Given: Use $d_k$ coordinates per head for Q and K. Start with independent, zero-mean, unit-variance coordinates and compute the variance of their dot product.</span></li>
    <li>If $Q=K$ is forced, what property does the raw score matrix have, and how is expressiveness limited? <span class="qa-given">Given: One self-attention head, $n$ positions, width $d_k$. Examine the matrix before masking and softmax.</span></li>
    <li>Why can Transformer training be parallel while generation is still token by token?</li>
    <li>If positional encoding is removed, exactly what information does the model lose? <span class="qa-given">Given: Compare an encoder with unrestricted attention and a decoder that keeps its causal mask. Neither has any other positional bias.</span></li>
  </ol>
</div>

## Next {#next}

Choose a task next: [BERT](bert.en.md) uses the encoder for bidirectional pretraining and text understanding; [Decoder-only](decoder-only.en.md) expresses conditional generation, dialogue, and code as autoregressive prediction over a token stream. You need not read every model in historical order. Original configurations and weight-sharing conventions here follow [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## Quick learning: the 2017 Transformer from input to next token {#quick-learning-one-2017-transformer-layer-from-end-to-end}

<details class="interview" markdown="1">
<summary>Encoder, decoder, and the boundary with modern decoder-only models</summary>

**Quick memory**: an encoder is self-attention plus an FFN. A decoder makes its self-attention causal (masked) and adds cross-attention. Residual paths and normalization wrap every sublayer.

**Reference answer**

> Source tokens enter the encoder after embedding and positional encoding. The decoder applies masked self-attention to the right-shifted target, reads the encoder states through cross-attention, and finally uses a linear vocabulary head plus softmax to predict the next token. Training parallelizes over all target positions; generation still has to be autoregressive.

<details markdown="1">
<summary><b>Deep dive</b>: why are both the target shift and the causal mask necessary?</summary>

The shift decides that each position's input is the previous true token. The causal mask decides that this position cannot read labels farther to the right in self-attention. Shifting without masking lets position $t$ read the input one step to its right, already in the first self-attention layer, and that input is exactly the token it must predict; masking without shifting hands the current position the embedding of the very token it has to predict.

</details>
</details>
