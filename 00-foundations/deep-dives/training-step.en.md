# What happens in one language-model training step

[中文](training-step.md) · **English**

> Reading time: about 6 minutes · Last reviewed: 2026-10

The customer typed “two iced.” In the [attention example](../core/multi-head-attention.en.md), 75% was the weight one head gave “two.” Now we want a different number: the probability the model assigned to the word the customer actually typed next.

## Which row predicts “lattes”? {#coffee-order}

<!-- path:step -->

Take the full order, `two | iced | lattes | to go`. Each piece counts as one token in our toy vocabulary, including “to go.” The customer supplied “two iced,” so we’ll score only the last two predictions. Cover “lattes” and “to go” on the receipt before you make the first prediction.

<!-- widget:coffee-receipt -->

<details markdown="1">
<summary>Uncover the receipt one piece at a time</summary>

Stop at “iced” and predict “lattes.” Then show the model the actual word “lattes” and have it predict “to go.” Even if it guessed “coffees,” we still give it “lattes” for the next prediction. Training on the actual prefix this way is called **teacher forcing**.

<div class="compact-table" markdown="1">

| Read through | Predict | Probability of target |
| --- | --- | --- |
| iced | lattes | 0.50 |
| lattes | to go | 0.25 |

</div>

The model gave the right answer less probability on the second row. That should cost more. **Cross-entropy** turns the probability $p$ of the correct token into $-\ln p$. If logarithms are new to you, start with this: a probability of 1 costs nothing, and lower probabilities cost more.

The two losses are about 0.693 and 1.386. We divide by 2 because we scored two targets. Using the unrounded numbers, the average is **1.040**:

$$
\begin{aligned}
L&=\frac{-\ln(0.5)-\ln(0.25)}{2}\\
 &\approx 1.040.
\end{aligned}
$$

</details>

**What actually changes?** Take the prediction of “lattes.” The model gives each vocabulary entry a raw score, or **logit**. Softmax converts the scores into probabilities. Raising the score for the correct word, with the rest fixed, lowers the loss.

<details markdown="1">
<summary>Follow the 0.50 through one update</summary>

The model gave “lattes” a probability of 0.50. Its target is 1. From [the earlier derivation](../from-linear-to-neural.en.md#connecting-to-the-transformer), the gradient of this prediction’s loss with respect to that score is $0.50-1=-0.50$. Averaging the two losses scales this contribution to $-0.25$.

Imagine a bias that affects only this one score at this one position. With a learning rate of 0.1, plain gradient descent would increase it by $0.1\times0.25=0.025$. That changes the **score**. It doesn’t change the probability directly to 0.525. Real parameters are often shared, so we sum contributions from other positions too.

</details>

Cover “lattes” on the receipt. Can you explain why we check the row for “iced,” and why we still need the unscored prompt “two iced”? If so, [try completing an order without the receipt](kv-cache-and-inference.en.md).

Below, follow those predictions into a training batch. On a first pass, match the `labels` and `mask` to the rows of the table. For the architecture, see [Decoder-only](../core/decoder-only.en.md). For training versus generation, see [language-model objectives](language-model-objective.en.md).

## Align each prediction with its target

<!-- path:step -->

Replace “two iced” with a question and shorten the completion to a single answer token. Add a beginning marker (BOS), a separator (SEP), an end marker (EOS) and padding (PAD). This time we’ll score EOS too, so the model can practice when to stop.

Use the invented sequence `[BOS, question, SEP, answer, EOS, PAD]`, with each word treated as one teaching token. The output at position 2, `SEP`, predicts the answer at position 3—not itself.

| Input position | Current token | Next-token target | Scored in answer-only loss |
| --- | --- | --- | --- |
| 0 | BOS | question | No |
| 1 | question | SEP | No |
| 2 | SEP | answer | Yes |
| 3 | answer | EOS | Yes |
| 4 | EOS | PAD | No |

A manual loss aligns `logits[:, :-1]` with `input_ids[:, 1:]`. If the loss mask marks scored targets by token position (here `[0, 0, 0, 1, 1, 0]`: `answer` and `EOS`), take its `[:, 1:]` slice, `[0, 0, 1, 1, 0]`, which matches the table rows. If the model implementation already shifts internally, do not shift twice. The [Hugging Face causal LM tutorial](https://huggingface.co/docs/transformers/tasks/language_modeling) illustrates an interface where the model handles alignment.

## Three masks, three different jobs

<!-- path:step -->

- **Causal mask:** let each position see only itself and earlier tokens.
- **Padding mask:** prevent treating padding as valid context.
- **Loss mask:** choose which target positions contribute to the objective.

Excluding the question from loss **does not hide it from the model**. Answer predictions still depend on it, and shared parameters can receive gradients through that computation.

When packing independent examples into one sequence, decide whether attention may cross sample boundaries. EOS is a token, not an isolation barrier; enforce boundaries explicitly if independence is required.

## Five operations on a batch

<!-- path:step -->

```mermaid
flowchart TD
    A["Token IDs + attention / loss masks"] --> B["Forward: B × T × V logits"]
    B --> C["Align next-token targets; score valid tokens"]
    C --> D["Backward: accumulate parameter gradients"]
    D --> E["Optimizer step: update trainable parameters"]
    E --> F["Clear gradients for the next step"]
```

In the diagram, $B$ counts sequences, $T$ is the padded length and $V$ is the vocabulary size. Each position produces $V$ scores. Pass the logits straight to the cross-entropy loss function without applying softmax first. For $M$ scored targets, the two-term average from the receipt becomes:

$$L=\frac{1}{M}\sum_{b,t}m_{b,t}\left[-\log p_\theta(x_{b,t}\mid x_{b,<t})\right],\qquad M=\sum_{b,t}m_{b,t}.$$

Here $m_{b,t}$ marks **target positions**. A batch with no valid targets needs an explicit skip or error, not division by zero. See [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/main/generated/torch.nn.CrossEntropyLoss.html) for `ignore_index` and reduction semantics.

<span id="token-mean"></span>

## What a larger batch changes

<!-- path:step -->

<!-- path:result -->

Suppose two microbatches contain 2 and 8 valid tokens, with mean losses of 1 and 3. Averaging the means gives 2; averaging all tokens gives $(2\times1+8\times3)/10=2.6$. These are different objectives.

Gradient accumulation therefore involves more than calling backward repeatedly. To match a large-batch token average, normalize by the total valid-token count and account for any additional framework or distributed averaging. `backward()` accumulates gradients; `optimizer.step()` updates parameters. Their call counts need not match.

## One computation chain, different training settings

<!-- path:optional -->

| Setting | Data and scored targets | What does not follow automatically |
| --- | --- | --- |
| Causal pretraining | Predict subsequent valid tokens in text sequences | Instruction-following behavior |
| Answer-only SFT | Questions provide context; assistant answers usually receive loss | Identical masking across all SFT tools |
| Visual instruction SFT | Add visual conditioning and score target answers | Actual use of the image |

These are training settings, not three mutually exclusive architectures. SFT can also use full-sequence loss; specify what the implementation does.

## Small checks before a big run

<!-- path:optional -->

The [lab file](../code/multimodal_math.py) implements a pure-Python masked next-token loss. Tests check padding invariance, correct shifting, and optional agreement with PyTorch.

```bash
python -m unittest discover -s site/tests -p 'test_multimodal_math.py'
```

For a real small model, first overfit a tiny batch, check finite gradients and expected parameter updates, then evaluate loss and task behavior on non-overlapping validation data. Memorizing the tiny batch checks the training path, not generalization.

To see this chain take image inputs, read [visual language models](../../03-multimodal-learning/vision-to-language.en.md), which separates adding a new input from changing the learning objective. The next note on the training route is [multi-token prediction](multi-token-prediction.en.md).
