# BLEU, ROUGE, edit distance and perplexity: what does the score compare?

[中文](text-metrics.md) · **English**

> Last reviewed: 2026-10 · Start here: [What counts as success?](README.en.md)

An answer can be a nearly perfect transcription and still send a passenger to the bus stop at the wrong time. Try scoring the same three replies before choosing a metric.

## Choose the comparison first

<!-- path:step -->

<span id="same-departure"></span>

The timetable says **10:00**. For this morning bus, the reference answer is `the bus leaves at ten`. Here are three possible replies, split on spaces exactly as printed:

- A: `the bus leaves` — a sentence fragment with no time.
- B: `the bus leaves at nine` — fluent, but an hour early.
- C: `departure: 10:00` — the time a passenger needs, without a single word from the reference.

Use unsmoothed, equally weighted BLEU-2. For ROUGE-1, count the share of reference words covered. Word error rate (WER) counts edits per reference word, so lower is better.

<div class="compact-table" markdown="1">

| Score | A | B | C |
| --- | ---: | ---: | ---: |
| BLEU-2 | 0.5134 | 0.7746 | 0 |
| ROUGE-1 recall | 3/5 | 4/5 | 0/5 |
| WER ↓ | 2/5 | 1/5 | 5/5 |
| Correct time? | Missing | No | Yes |

</div>

All three text metrics favor B over C. For a **transcription** task, counting one substitution in B makes sense. For a **timetable question**, extract the time, allow equivalent forms such as “ten” and “10:00” in this morning context, and compare it with the timetable. The reference wording isn't the task.

Why no perplexity (PPL) row? Keeping these three strings tells us nothing about the probabilities the model assigned to the reference tokens. The worked example later in the note starts with those probabilities instead.

<details markdown="1">
<summary>Which metric fits translation, summarization, or transcription?</summary>

| Metric | What it compares | Useful for | Does not directly establish |
| --- | --- | --- | --- |
| BLEU | Candidate n-grams matched in references | Corpus-level translation comparisons under fixed protocols | Factual or semantic correctness |
| ROUGE-N | Reference n-grams covered | Clues about summary coverage | Whether the content was negated or misunderstood |
| ROUGE-L | Longest common subsequence | Overlap and relative order | Complete semantic relationships |
| Edit distance / CER / WER | Substitutions, deletions, insertions | OCR and speech transcription | Whether a paraphrase is acceptable |
| Perplexity | Probability of fixed evaluation text | Language-model fit | Usefulness of freely generated answers |

</details>

The examples below use already-tokenized short sentences. `split()` is an English teaching convention, not a Chinese evaluation tokenizer. For checks beyond the wording of the reply, see [the evaluation stack](evaluation-stack.en.md).

## BLEU: repetition and short answers should not win

<!-- path:step -->

BLEU uses clipped counts: an n-gram cannot match more often than it occurs in the reference. Three candidate occurrences of `red` match at most one if the reference has one. With multiple references, each n-gram uses the largest count in an individual reference, not a concatenation of all references. [Original paper, §2](https://aclanthology.org/P02-1040.pdf)

For one reference, candidate length $c$, reference length $r$, and clipped precision $p_n$:

$$
\begin{gathered}
\operatorname{BLEU}_N=\\
BP\exp\left(\frac1N\sum_{n=1}^N\log p_n\right),\\
BP=\exp\left(\min(0,1-r/c)\right).
\end{gathered}
$$

An empty candidate is handled separately as zero. The brevity penalty discourages returning only an easy-to-match fragment.

Take reference `the bus leaves at ten` and candidate `the bus leaves`. Every candidate unigram and bigram matches, but the candidate contains only 3 words while the reference has 5.

<!-- path:result -->

Under this teaching formula, BLEU-2 is $e^{1-5/3}\approx0.5134$, not 1.

Now use `the bus leaves at nine`. Lengths match, unigram precision is 4/5, and bigram precision is 3/4. BLEU-2 is $\sqrt{0.8\times0.75}\approx0.7746$. The time is wrong yet the score is higher. If departure time is the task, exact field accuracy is the direct measure.

<!-- widget:step-bleu -->

### A runnable small version

```python
from collections import Counter
import math

def ngram_counts(tokens, order):
    if type(order) is not int or order < 1:
        raise ValueError("order must be a positive integer")
    return Counter(tuple(tokens[start:start + order])
                   for start in range(len(tokens) - order + 1))

def bleu_example(candidate, reference, max_order=2):
    if type(max_order) is not int or max_order < 1:
        raise ValueError("max_order must be a positive integer")
    if not reference:
        raise ValueError("reference must not be empty")
    if not candidate:
        return 0.0
    precisions = []
    for order in range(1, max_order + 1):
        proposed = ngram_counts(candidate, order)
        expected = ngram_counts(reference, order)
        total = sum(proposed.values())
        matches = sum((proposed & expected).values())
        if total == 0 or matches == 0:
            return 0.0
        precisions.append(matches / total)
    penalty = math.exp(min(0.0, 1 - len(reference) / len(candidate)))
    return penalty * math.exp(sum(map(math.log, precisions)) / max_order)

reference = "the bus leaves at ten".split()
assert math.isclose(bleu_example("the bus leaves".split(), reference), math.exp(-2 / 3))
assert math.isclose(bleu_example("the bus leaves at nine".split(), reference), math.sqrt(0.6))
assert bleu_example(["red", "red", "red"], ["red", "blue"], 1) == 1 / 3
```

This implements a single-reference, single-sentence, equally weighted, unsmoothed teaching variant. It returns zero if any n-gram order has no matches. Production evaluation must specify order, smoothing, multiple references, and short-sentence handling. Corpus BLEU aggregates counts before scoring; it is not the arithmetic mean of sentence BLEU. [SacreBLEU](https://github.com/mjpost/sacrebleu) records a signature covering tokenization, casing, smoothing, and related settings.

## ROUGE: word coverage is not meaning coverage

<!-- path:step -->

Single-reference ROUGE-N recall divides matching n-grams by reference n-grams. Precision and F1 can also be reported; “ROUGE improved” does not identify which variant was used. [Original paper](https://aclanthology.org/W04-1013.pdf)

<!-- path:result -->

For reference `the valve is open` and candidate `the valve is not open`, ROUGE-1 recall is 1, precision is 4/5, and F1 is 8/9. One negation reverses the conclusion while word coverage remains high.

ROUGE-L uses the longest common subsequence (LCS). Matches need not be adjacent but must retain relative order. `we ship today` and `today we ship` have LCS length 2, not 3. This adds order beyond a bag of words, without understanding negation. Sentence-level ROUGE-L and summary-level `rougeLsum` also require separate treatment.

### Compute subsequences and edits together

Both algorithms below use prefix dynamic programming with $O(mn)$ time and $O(n)$ rolling-array memory, where $m$ and $n$ are the lengths of the first and second sequences. LCS maximizes retained order; edit distance minimizes modification cost.

```python
def lcs_length(left, right):
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for column, right_token in enumerate(right, start=1):
            current.append(previous[column - 1] + 1 if left_token == right_token
                           else max(previous[column], current[-1]))
        previous = current
    return previous[-1]

def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for row, left_token in enumerate(left, start=1):
        current = [row]
        for column, right_token in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (left_token != right_token)))
        previous = current
    return previous[-1]

assert lcs_length("we ship today".split(), "today we ship".split()) == 2
assert edit_distance("we ship today".split(), "today we ship".split()) == 2
assert edit_distance("1280", "1230") == 1
assert lcs_length([], ["word"]) == 0
assert edit_distance([], ["one", "two"]) == 2
```

Both word-level checks give 2, for different reasons. The longest common subsequence counts the words we can **keep in order**: `we ship`. Edit distance counts the **operations**: delete `today` from the end, then insert it at the beginning. There is no single move operation here.

Substitution, insertion, and deletion each cost 1 here. Transcribing `1280` as `1230` makes one character error, giving CER 1/4, while exact amount-field accuracy is zero. They answer different questions.

WER normally divides by reference words; CER by reference characters. Many insertions can produce an error rate above 100%. An empty reference needs an explicit policy, not a silently added epsilon. For combining marks or emoji, specify whether “character” means a Unicode code point or a user-perceived grapheme.

## Perplexity evaluates a fixed text, not the model's own essay

<!-- path:step -->

Suppose the next two tokens in a test text are `bus` and `leaves`. We give the model the actual preceding text and inspect the probabilities it assigns to the tokens that **really occur**. We do not ask it to write something and then score its own output.

| Scored target | Probability of the actual token | Negative log-probability (NLL, natural log) |
| --- | --- | --- |
| `bus` | 0.5 | About 0.693 |
| `leaves` | 0.25 | About 1.386 |

<!-- path:result -->

The average NLL is about 1.040. Exponentiating gives **PPL ≈ 2.828**.

Lower probabilities on the test text produce a higher score. For $T$ scored targets, those same two steps are:

$$
\begin{gathered}
\operatorname{PPL}=\\
\exp\left(-\frac1T\sum_{t=1}^T\log p(x_t\mid x_{<t})\right).
\end{gathered}
$$

Equivalently, PPL is the reciprocal of the geometric mean probability assigned to the actual tokens, not the reciprocal of accuracy. If every target receives probability $1/4$, PPL is 4. In general, 2.828 does not mean that each position literally has 2.828 equally likely choices. Natural logs go with `exp`; base-2 logs go with $2^{\text{average loss}}$.

**Lower PPL means better prediction of this test text, not necessarily more useful answers.** Changing the data, tokenizer, context, or scored positions can invalidate a comparison. Two implementation details deserve particular care.

### Unequal batches should not receive equal weight {#ppl-aggregation}

Suppose batch A contains 2 scored targets with PPL 2, while batch B contains 8 with PPL 8. Averaging the scores gives 5, but B contains four times as many predictions.

Instead, add the NLL totals and target counts, then exponentiate once:

$$
\begin{gathered}
\operatorname{PPL}_{\text{all}}=\\
\exp\!\left(\frac{2\ln2+8\ln8}{10}\right)\\
\approx6.063.
\end{gathered}
$$

The same rule applies across devices: sum **total NLL and scored-token count** separately, divide, and exponentiate. Do not average device-level perplexities.

### Sliding windows can reuse context without scoring targets twice {#ppl-windows}

Suppose the model accepts 4 tokens at a time and the test sequence has 6. There is no BOS in this example, so A has no preceding context and is not scored. Letters stand for tokens:

| Input window | Context only | Scored targets | Target count |
| --- | --- | --- | --- |
| `A B C D` | A | B, C, D | 3 |
| `C D E F` | C, D | E, F | 2 |

The second window keeps C and D as context for E and F without scoring C or D again. There are 5 scored targets overall, not 6 or the sum of both window lengths. A smaller stride usually supplies more context but requires more forward passes. Record the window length, stride, BOS/EOS handling, and document boundaries as part of the evaluation protocol. [Context-window guidance](https://huggingface.co/docs/transformers/perplexity)

<!-- widget:step-ppl-windows -->

<details markdown="1">
<summary>Count the labels after shifting, not before</summary>

This example uses the common causal-LM convention: inputs and labels are initially aligned, logits at position $t$ predict the label at $t+1$, and `-100` excludes a target from the loss. **Counting valid labels after the shift** avoids guessing whether to subtract one per row.

```python
import math
import torch
import torch.nn.functional as functional


def causal_nll_totals(logits, labels):
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected aligned [batch, length, vocab] logits and labels")
    shifted_labels = labels[:, 1:]
    count = int((shifted_labels != -100).sum())
    if count == 0:
        raise ValueError("No scored targets after the causal shift")
    total = functional.cross_entropy(
        logits[:, :-1, :].double().reshape(-1, logits.shape[-1]),
        shifted_labels.reshape(-1), ignore_index=-100, reduction="sum",
    )
    return total, count


uniform_logits = torch.zeros(1, 4, 6)
first_labels = torch.tensor([[-100, 1, 2, 3]])
second_labels = torch.tensor([[-100, -100, 4, 5]])
first_total, first_count = causal_nll_totals(uniform_logits, first_labels)
second_total, second_count = causal_nll_totals(uniform_logits, second_labels)
assert (first_count, second_count) == (3, 2)
average_nll = (first_total + second_total) / (first_count + second_count)
assert math.isclose(math.exp(float(average_nll)), 6.0)
```

This is a scoring example, not a model evaluation result. Real evaluation also requires dropout to be disabled and correct causal/padding masks. A `-100` label affects the loss, not what the model can read. With left padding and no BOS or valid predecessor, also exclude the prediction of the first real token from a padding position. Packed samples need correct document boundaries.

The second row already has just two valid labels, both retained after shifting. Subtracting the batch size from that count would incorrectly leave one. Inspect the labels actually passed to cross-entropy rather than assuming a denominator formula.

</details>

BERT's masked-token scores do not use this autoregressive probability factorization. Masking tokens individually can define [pseudo-perplexity](https://aclanthology.org/2020.acl-main.240/), but it uses different context and has different computational costs; it is not directly comparable with the PPL above. Use PPL to examine language modeling, and evaluate factuality, preferences, and task success separately.

## Are these metrics still useful in 2026?

<!-- path:step -->

Yes, but not as universal model-quality scores. New models do not invalidate the definitions; tasks, evaluation data, and required evidence change.

| Actual task | Checks worth retaining | What else is needed |
| --- | --- | --- |
| OCR or speech transcription | CER / WER | Key fields, missing lines, speakers, timestamps |
| Translation | Protocol-controlled BLEU / chrF | Meaning, named entities, human review |
| Summarization | ROUGE and length | Factual consistency, omissions, source support |
| RAG answers | Exact match / field checks | Retrieved evidence, attribution, unanswerability |
| Agents | Final text as an auxiliary signal | Actual state changes, execution, side effects |

Semantic metrics such as [BERTScore](https://arxiv.org/abs/1904.09675) compare contextual representations; [COMET](https://aclanthology.org/2020.emnlp-main.213/) learns translation-quality assessment. They capture more than lexical overlap but still depend on the model, training data, and domain. They do not automatically replace fact checking. LLM judges also require [calibration](llm-as-a-judge/calibration.en.md).

Keep dataset version, tokenization and normalization, reference count, implementation version, aggregation, and failure examples together. Small differences need paired uncertainty estimates rather than conclusions based on an extra decimal place. For paired uncertainty, see [Is the metric robust?](metric-robustness.en.md); next: [Benchmarks and long-context tests](benchmark-protocols.en.md).
