# Tokenization: text to IDs

[中文](tokenization.md) · **English**

> Reading time: ~12 min · Last reviewed: 2026-10

The café’s wait-time model took a number: how many cups? Now we want to autocomplete an order. A customer types “two iced” and the app suggests “lattes.” **How does the model read those words?**

## Look up the words on the receipt {#coffee-order}

<!-- path:step -->

Imagine a very short menu. A **tokenizer** splits the text into pieces called **tokens**. Give each piece an integer, its **token ID**. Here’s a tiny vocabulary with a pair of numbers for each entry.

<div class="compact-table" markdown="1">

| Piece | ID | Two numbers |
| --- | --- | --- |
| two | 12 | [1, 0] |
| iced | 7 | [0, 1] |
| hot | 8 | [0, −1] |
| lattes | 31 | [1, 1] |

</div>

<!-- path:result -->

Split the order into `two | iced | lattes`. The IDs are `[12, 7, 31]`.

The ID for “two” is 12, but nobody ordered twelve coffees. **An ID is just a row number.** The model looks up that row in an **embedding table** and does arithmetic on the list of numbers it finds there, called a **vector**.

<!-- path:turn -->

**Make those lattes hot instead.** Which ID changes? Which of the three vectors do you have to look up again?

<details markdown="1">
<summary>Check the order for “two hot lattes”</summary>

The IDs are now `[12, 8, 31]`. Only the middle row changes, from `[0, 1]` to `[0, −1]`. Three rows of two numbers give us a `3 × 2` matrix.

We made up the split, IDs and numbers for this exercise, leaving spaces implicit. Real models learn their embeddings. You shouldn’t expect to find a single coordinate for temperature. At lookup time, “lattes” has the same vector in both orders. The model can distinguish the two uses once it takes the earlier words into account.

</details>

<!-- widget:coffee-receipt -->

**Try a different split.** Suppose “lattes” becomes “lat” and “tes.” Each row still holds two numbers. How many rows do you need now? If you got four, [see what attention can read at “iced”](multi-head-attention.en.md). To find out why a tokenizer might split a word, keep reading.

## Each token takes up a position {#the-model-receives-token-ids}

<!-- path:step -->

Keep `playing` whole and you get one ID, so you look up one row. Split it into `play` and `ing` and you look up two. The word on the screen hasn’t changed, but the model has an extra position to process. A decoder with a KV cache also has another set of keys and values to store.

## How text is split into tokens {#step-1-how-text-is-split-into-tokens}

<!-- path:step -->

The segmentation and IDs below are illustrative, not output from a particular tokenizer:

```text
"unbelievable!" → ["un", "believ", "able", "!"] → [431, 9821, 612, 5]
```

The model uses an embedding table to look each ID up as a vector:

$$x_t = E[\text{token\_id}_t], \qquad E \in \mathbb{R}^{|V| \times d}$$

$|V|$ is the vocabulary size and $d$ is the model dimension. The tokenizer decides how long the sequence is; the embedding decides which continuous vector each discrete symbol starts from.

## Why not just split on words {#step-2-why-not-just-split-on-words}

<!-- path:step -->

The intuition is reasonable, but a real-world word list has no end: new names, spelling variants, code, emoji, and other languages cannot all be listed. Making every character a token can produce longer sequences; characters absent from the base alphabet can still be unknown inputs.

A subword tokenizer is the compromise between the two: frequent fragments stay whole, and rare words are split into smaller units.

| Granularity | Advantage | Cost |
| --- | --- | --- |
| word | short sequences, intuitive semantics | vocabulary explosion, severe unknown-word problem |
| character | combines known characters without listing every word | unseen characters still need handling; sequences can be longer |
| byte | a complete byte alphabet can represent any UTF-8 text | a base unit is not necessarily a character; sequences can be longer |
| subword | vocabulary size and sequence length reasonably balanced | segmentation depends on the corpus; boundaries do not always match human intuition |

## How BPE merges common fragments {#step-3-how-bpe-merges-common-fragments}

<!-- path:step -->

Byte Pair Encoding knows nothing about word roots and nothing about grammar. It just keeps asking: **which two adjacent symbols appear together most often?** Then it glues them together.

```text
l o w </w>
l o w e r </w>

most frequent pair: (l, o)  →  lo
next round:         (lo, w) →  low
```

Each word occurs once, so both `(l, o)` and `(o, w)` have a count of two. Break the tie in favor of `(l, o)`. Now `lo` sits next to `w` in both words, so the next merge produces `low`. Training saves that **ordered list of merges**. When encoding a new word, the tokenizer follows the learned order rather than counting pairs again. [BPE for subword tokenization, §3.2](https://aclanthology.org/P16-1162/)

For two worked merges and the differences between BPE, WordPiece, Unigram, and byte fallback, continue to [tokenizer algorithms](../deep-dives/tokenizer-algorithms.en.md). This page first completes the input pipeline.

<details markdown="1">
<summary><b>Deeper</b>: why token boundaries affect model behavior</summary>

If the same concept is 1 token in one language and 5 tokens in another, the latter takes up more context, more attention compute, and more prediction steps. How digits, whitespace, and code are split also changes the difficulty of arithmetic and copying tasks.

So the tokenizer is not inconsequential preprocessing; it defines the basic unit of the model's prediction problem.

</details>

## Four objects that are easy to confuse {#four-objects-that-are-easy-to-confuse}

<!-- path:optional -->

1. **Vocabulary**: the static mapping between tokens and IDs.
2. **Merge rules / model**: how raw symbols are combined into tokens.
3. **Normalizer / pre-tokenizer**: how case, Unicode, whitespace, and the like are handled before text reaches the model.
4. **Special tokens**: BOS, EOS, PAD, and the role boundaries in chat templates.

`decode(encode(text))` should normally recover the text, but normalization can make the round trip not byte-for-byte reversible. PAD exists only to align sequences within a batch and should not be treated as content by the model; EOS is the real signal that generation should stop.

## How a conversation becomes a string of IDs the model can read {#how-a-conversation-becomes-a-string-of-ids-the-model-can-read}

<!-- path:step -->

### 1. Chat templates serialize role structure {#1-chat-templates-serialize-role-structure}

An application may represent a conversation as

```json
[
  {"role": "system", "content": "You are a helpful assistant"},
  {"role": "user", "content": "How are you?"}
]
```

The Transformer does not process this message list directly. A chat template first
serializes the messages into the format seen during training. A ChatML-style rendering
might be

```text
<|im_start|>system
You are a helpful assistant<|im_end|>
<|im_start|>user
How are you?<|im_end|>
<|im_start|>assistant
```

At inference time the final assistant marker has no answer after it; generation begins
there. Other checkpoints may use `[INST]...[/INST]`, header tokens, or entirely
different formats. The **chat template must match the checkpoint and tokenizer** rather
than being copied across model families.

### 2. Special tokens are still vocabulary symbols {#2-special-tokens-are-still-vocabulary-symbols}

To the model, system, user, assistant, and message boundaries eventually become token
IDs. If `<|im_start|>` is registered as a special token, it normally maps to one ID;
otherwise it may be split into ordinary pieces. Whether a role name occupies one token
or several also depends on the vocabulary.

The architecture contains no hard-coded rule that says “system has highest priority.”
The model learns the usual effect of these symbols from repeated combinations of role
markers, message content, and target responses in its training data.

Do not copy numeric IDs from a screenshot. Special-token strings, IDs, stop sets, and
embeddings are part of a specific tokenizer/checkpoint protocol and must be loaded again
when the model changes.

### 3. The full boundary: messages → template → IDs → embeddings {#3-the-full-boundary-messages-template-ids-embeddings}

Here is where the four IDs from `unbelievable!` fit in. Suppose the text still splits the same way inside the message. Its four IDs select rows 431, 9821, 612 and 5. If the tokenizer recognizes `<|im_start|>` as a single special token, that marker gets one more lookup. The role, newlines and closing marker still need counting. **Four content tokens do not make a four-token prompt.**

$$
\boxed{
\text{structured messages}
\xrightarrow{\text{chat template}}
\text{serialized token text}
\xrightarrow{\text{tokenizer}}
\text{token IDs}
\xrightarrow{\text{embedding table}}
\text{vectors}
}
$$

Libraries often wrap template rendering and tokenization in one function, but their
conceptual responsibilities remain distinct. The template determines the ordering of
roles and message boundaries; the tokenizer selects vocabulary units; the embedding
table turns integers into model-width vectors.

A chat template does not alter the attention equation. It gives an ordinary token
sequence a learnable grammatical structure.

Avoid duplicating special tokens in actual code. In Transformers v5.20.0 (checked October 2026), if you render with `apply_chat_template(tokenize=False)` and tokenize separately, use `add_special_tokens=False`; `tokenize=True` combines the two steps and, because `return_dict` now defaults to `True` in v5, returns a dict with `input_ids` rather than a bare list of ids. [Official guidance](https://huggingface.co/docs/transformers/v5.20.0/chat_templating)

## Connecting the output shapes to the neural network {#connecting-the-output-shapes-to-the-neural-network}

<!-- path:step -->

Suppose a batch holds 4 texts, the padded length is 12, and the model dimension is 768:

```text
token_ids       (B, T)    = (4, 12)
attention_mask  (B, T)    = (4, 12)
embeddings      (B, T, d) = (4, 12, 768)
```

<!-- path:result -->

The tokenizer ends at `(B, T)`; the neural network begins at `(B, T, d)`.

## Experiment: compare different tokenizations {#experiment-compare-different-tokenizations}

<!-- path:optional -->

Run [`../code/tokenizer_from_scratch.py`](../code/tokenizer_from_scratch.py). It trains a miniature BPE using only the Python standard library, with no extra dependencies. Change the training corpus and you can watch directly why the same sentence gets split into completely different tokens under another corpus.

This teaching implementation collapses whitespace, maps unseen characters to `<unk>`, and has no byte fallback. Its `decode_tokens` method reconstructs token strings, not a lossless round trip through IDs. Try repeated spaces and a character absent from the training corpus to see the distinction.

## Self-check {#self-check}

<div class="taste-check">
  <strong>Before closing the page, try answering without jargon:</strong>
  <ol>
    <li>How can a new name be split into known pieces? What extra mechanism is needed if even its characters are unknown?</li>
    <li>Why can the same sentence cost a different amount of inference when the tokenizer changes?</li>
    <li>At which step does <code>(B, T)</code> become <code>(B, T, d)</code>? <span class="qa-given">Given: The input contains token IDs. $B$ is batch size, $T$ sequence length, $d$ embedding width and $V$ vocabulary size.</span></li>
  </ol>
</div>

## Where to read next {#where-to-read-next}

After the lookup, each position has a vector, but it knows nothing about its neighbors yet. For a model that carries information forward one word piece at a time, see [RNNs and LSTMs](recurrent-models.en.md). To stay on the Transformer route, follow “Next core note” below.

## Quick learning: what a tokenizer does at the model boundary {#quick-learning-what-a-tokenizer-does-at-the-model-boundary}

<details class="interview" markdown="1">
<summary>What does each step do: chat template, tokenizer, embedding lookup?</summary>

**Reference answer:** The template writes down who said what in the format the model saw in training. The tokenizer turns that text into IDs; the embedding lookup turns those IDs into vectors. Special tokens marking message boundaries go through the same lookup. The Transformer doesn't receive message objects or have separate rules built into its architecture for `system`, `user`, and `assistant`.

<details markdown="1">
<summary><b>Deep dive</b>: why can tokenizers and chat templates not be swapped freely across models?</summary>

Whether a special string is a single token, which ID it maps to, and how the start and end of an assistant turn are written are all part of the model's training distribution. A template that does not match the vocabulary splits structural markers into pieces or maps them to the wrong IDs; even when the tensor shapes are fine, the protocol the model sees has already changed.

</details>
</details>
