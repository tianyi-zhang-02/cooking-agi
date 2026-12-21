# LLM study guide

[中文](llm-interview.md) · **English**

Registration used to close on Friday. The organizers moved the deadline to **Thursday at 6 pm**, but the event assistant still says Friday. A teammate checked the search logs: “We found the update. Why did we get this wrong?”

[Try six experiments with this question](system-design/rag.en.md#event-case). Start with the notice the assistant actually saw, then change a token or move a label and see what breaks.

## Which notice reached the model? {#evidence}

Here are two records from the same request. Where did Thursday disappear?

<div class="compact-table" markdown="1">

| Stage | What the log shows |
| --- | --- |
| Search results, in order | Old: Friday → New: Thursday at 6 pm |
| Text sent to the model | Registration closes on Friday. |

</div>

Would you change retrieval, change how you build the prompt, or fine-tune the model on the new notice?

<details markdown="1">
<summary>How a search hit went missing</summary>

The prompt builder had room for one notice. The old version came first, so the update got cut. **Select the version in effect for this event** before assembling the prompt. Replay the request and check that the model actually gets “Thursday at 6 pm.”

If the update is missing from the first record, check the index and filters. But suppose the second record contains only the new notice and the assistant still says Friday.

Change Thursday to Wednesday. Keep the question and decoding settings fixed. Does the answer change too? Now remove the deadline. Can the assistant say the notice doesn’t specify one? A lucky guess is unlikely to survive both tests.

That’s the appeal of retrieval-augmented generation (RAG) here. When the date changes again, you can update the source without retraining. We’ll come back to [training](#training) if the assistant keeps guessing even with the right evidence in front of it.

</details>

[Trace a missing passage](system-design/rag.en.md) · [Diagnose a retrieval miss](self-check.en.md#practice-note-e022216bbaa9de19)

## Which “Thu” can it see? {#attention}

Use six tokens for the corrected prompt and three for the answer. This keeps the math small; a real tokenizer may split the text differently.

<div class="route-plain-tokens" markdown="1">

- Prompt, positions 1–6: `notice / Thu / 6 / pm / question / answer:`
- Answer, positions 7–9: `Thu / 6 / pm`

</div>

During training the model gets all nine tokens together. Position 6 predicts the next one. **How can it read “Thu” in the notice without seeing “Thu” in the answer?**

For one example, width 8 and two heads, write down the shapes of Q, K and the attention scores. Row 6 in one head starts with these scaled scores: `[0, ln 3, 0, 0, 0, 0]`. What weight does position 2 get?

<!-- widget:route-mask -->

<details markdown="1">
<summary>Work out row 6, then test the mask with a score of 1000</summary>

Each head gets 8 ÷ 2 = 4 dimensions. Q and K both have shape `[1, 2, 9, 4]`. Multiplying Q by the transpose of K gives `[1, 2, 9, 9]`. Divide by √4. Each row is a query position; each column is a position it might read.

Row 6 can read the first six columns, including itself. Before softmax, the causal mask sets the last three scores to negative infinity. Exponentiating gives 1, 3, 1, 1, 1, 1, then three zeros. Position 2 gets **3/8**.

Fill with zero instead and each of those last three entries contributes 1 to the denominator. Position 2 gets only 3/11. The future tokens together get another 3/11. Now the model can peek at the answer, making training loss look deceptively good.

```python
import numpy as np

def masked_weights(scores, visible):
    row = np.asarray(scores, dtype=float)
    if row.ndim != 1 or not 1 <= visible <= row.size:
        raise ValueError("expected a row with a nonempty visible prefix")
    row = np.where(np.arange(row.size) < visible, row, -np.inf)
    weights = np.exp(row - row.max())
    return weights / weights.sum()

scores = [0, np.log(3), 0, 0, 0, 0, 1000, 0, 0]
print(masked_weights(scores, 6))
```

Even a score of 1000 at position 7 must leave position 2 at 3/8. Apply the mask first, then subtract the largest visible score. If you subtract 1000 and exponentiate before masking, every visible exponential can underflow to zero.

</details>

[Walk through multi-head attention](../00-foundations/core/multi-head-attention.en.md#3-apply-softmax-to-every-row) · [Pick the visible cells](self-check.en.md#practice-note-0b4d171a9eb6f957)

## Which output predicts the first word? {#loss}

A teammate wants to score only the answer during supervised fine-tuning (SFT). They ignore the first six labels, then discard the first six model outputs too. **Does the model still get credit for predicting “Thu”?**

Draw three arrows from the outputs to their targets. The model assigns the correct tokens conditional probabilities of 0.5, 0.25 and 0.5. What’s the mean cross-entropy?

<details markdown="1">
<summary>Line up predictions and targets, one position apart</summary>

<div class="compact-table" markdown="1">

| Read through | Predict | Loss |
| --- | --- | --- |
| ⑥ answer: | ⑦ Thu | −ln 0.5 |
| ⑦ Thu | ⑧ 6 | −ln 0.25 |
| ⑧ 6 | ⑨ pm | −ln 0.5 |

</div>

Discard output 6 and you lose the first prediction. Position 7 sees the actual “Thu” from the answer even if the model guessed wrong. Using that correct history to predict “6” is called teacher forcing. We’re not training an end token here, so output 9 doesn’t count.

The full answer has conditional probability 0.5 × 0.25 × 0.5 = 1/16. Sum the negative log probabilities and divide by three: **ln(16) / 3 ≈ 0.924**. The hour alone accounts for half the total loss.

The [attention mask](#attention) controls **what the model can read**. The label mask controls **which predictions count**. The model needs to read the prompt even though we don’t ask it to repeat it. If your training API shifts labels internally, don’t shift them again.

</details>

[Inspect a labeled sequence](../05-post-training/sft-and-its-ceiling.en.md#mask-example) · [Spot the shift in a chat](self-check.en.md#practice-note-c8319af95f23eeb1)

## Would a lower temperature help? {#sampling}

At inference time there’s no answer key. On another request the first token has three possibilities: Friday at 0.6, Thursday at 0.3 and Wednesday at 0.1. The old date leads again.

Apply temperature first, then sample with top-p = 0.8. **If you lower the temperature from 1 to 0.5, will you see Thursday more often?**

<!-- widget:route-sampling -->

<details markdown="1">
<summary>Two tokens survive both times. Why do the odds change?</summary>

At temperature 1, start with Friday. Its probability of 0.6 falls short, but adding 0.3 takes us over 0.8. Renormalize over Friday and Thursday. Thursday gets 0.3 / 0.9 = **1/3**.

Halving the temperature doubles the logits. Equivalently, square the probabilities and renormalize. The weights are now in the ratio 36 : 9 : 1. Friday gets 36/46, just under 0.8, so we keep the first two again. Thursday gets only 9 / 45 = **1/5**.

At 0.25, the weights are 1296 : 81 : 1. Friday clears 0.8 on its own. Thursday drops out of the sample entirely. Greedy decoding would also get this wrong every time. The question is why the old date ranked first.

</details>

[See how sampling works](../00-foundations/core/decoding.en.md#top-p-nucleus-sampling-truncate-by-cumulative-probability) · [Check your top-p calculation](self-check.en.md#practice-note-d241444d7acb860a)

## What can we train on? {#training}

We fixed the bug in the logs. On other events, though, the assistant sometimes ignores a visible update or invents a missing deadline. How could you use each of these resources?

1. Editors wrote example answers, including what to ask when the time is missing.
2. Given the same notice, a reviewer chose “Thu 6 pm” over “Friday.”
3. An official calendar lets you score fresh answers from the model.

If all four samples for a question say Friday, can a comparison within that group teach the model to prefer Thursday?

<details markdown="1">
<summary>What demonstrations, preferences and scores tell you</summary>

**Demonstrations.** Start with SFT. Pair the question with different events, different dates and notices with no deadline at all. Otherwise the model might just learn to say Thursday more often.

**Preferences.** Direct preference optimization (DPO) uses the odds of the chosen response versus the rejected one under the same prompt. It rewards a shift toward the chosen response relative to a reference model. You can use the recorded pairs without sampling fresh answers at every step.

**A grader for new answers.** Sample from the current policy and use the scores to update it. PPO typically uses a critic to estimate the expected return from a state. GRPO commonly compares each answer with the group mean for that question.

Score a correct answer 1 and a wrong answer 0. Before any scaling, subtracting the mean from `[1, 0, 1, 0]` gives `[0.5, -0.5, 0.5, -0.5]`. Four wrong answers give four zeros after centering. That reward alone supplies no relative signal. Check whether sampling ever produces a good answer and whether the grader accidentally accepts “not Thu 6 pm.”

</details>

[Compare PPO and GRPO](../05-post-training/deep-rl/methods-map.en.md#policy-update) · [Examine a DPO pair](../05-post-training/deep-rl/methods-map.en.md#dpo-pair) · [Calculate the odds of a mixed group](self-check.en.md#practice-note-21287dcc95a3bda8)

## 55 out of 100 pass. What next? {#evaluation}

Replay 100 questions about notices held out of training. Count only questions that passed every preceding stage.

<div class="compact-table" markdown="1">

| Stage | Passed so far | Lost here |
| --- | --- | --- |
| Found the update | 80 | 20 |
| Kept it in the prompt | 70 | 10 |
| Answer matched the source | 60 | 10 |
| Gave both day and time | 55 | 5 |

</div>

How many more answers could you fix just by filling in missing times? With half a day for one experiment, what would you replace and what would you hold fixed?

<details markdown="1">
<summary>Estimate the upside, then isolate one change</summary>

Only five answers got the day right but missed the hour. Fixing all five takes us from 55 to **60** at best. Retrieval missed 20, but finding the right notice doesn’t guarantee a correct answer.

Insert the right notice directly into the prompt for those 20 misses. Keep the model, decoding and grading rules fixed. If 12 now pass and we keep the other 80 results, that’s **55 + 12 = 67 passes**. This tells us which questions benefited from better evidence. A real retriever change needs a full replay: it might lose notices the old one found.

Test three versions of each notice: original date, changed date and no date. Ask the same question each time. Count correct answers, successful updates and invented deadlines separately. A model that always says “Thu 6 pm” won’t get far.

</details>

[Follow the evaluation stages](../07-evaluation/evaluation-stack.en.md#3-how-do-100-questions-turn-80-into-55) · [Find where the score dropped](self-check.en.md#practice-note-3418ba8a4d6f0c13)

**Give a one-minute explanation without looking:** Where did Friday come from? Which log proves it? [How would you test](#evaluation) whether the fix holds the next time the event moves?

Now the answer is right, but it takes forever to see “Thu.” Follow [the same request through the serving system](inference-serving.en.md).
