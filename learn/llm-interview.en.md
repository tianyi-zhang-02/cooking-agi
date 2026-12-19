# LLM interview prep

[中文](llm-interview.md) · **English**

Registration for a community event now closes **Thursday at 6 pm**, a day earlier than planned. Someone asks, “When does registration close?” The assistant still says Friday. Where would you look first?

Start with the notice the model read. Try each problem before opening the answer. By the end, you should be able to design a test: **Did the assistant use the notice or just guess the right date?**

Jump to [coding](#attention), [choosing a training method](#training) or [evaluation](#evaluation).

## Which notice did the model see? {#evidence}

“We indexed the new notice and retrieval found it. Maybe we should fine-tune the model.” Which two logs would you ask for before taking that advice?

**Try a controlled change.** Edit just the date in the notice. Keep the rest of the input and the decoding settings fixed. What would send you back to retrieval? When would you investigate the model instead?

<details markdown="1">
<summary>How can a retrieval hit still lead to a wrong answer?</summary>

Compare the retrieved passages, their versions and their order with the exact prompt sent to the model. They may tell different stories.

- Only the old notice came back. Check index freshness and filters that might exclude the update.
- Both came back, but the old one ranked first and the new one got cut. Check passage selection and truncation. Even a better model wouldn’t see Thursday.
- Only the new notice made it into the prompt, yet the assistant says Friday. Try Wednesday and see if the answer follows the edit. Then remove the date. Can it say the notice doesn’t specify one?

Retrieval-augmented generation (RAG) lets the assistant consult the current notice. You shouldn’t have to retrain every time a deadline changes. If the model keeps guessing even with clear evidence, examples of how to answer from that evidence may help.

</details>

[Trace a missing passage](system-design/rag.en.md) · [Diagnose a retrieval miss](self-check.en.md#practice-note-e022216bbaa9de19)

## Write one row of attention {#attention}

Give the model only the updated notice. To keep the math small, count each item below as one token. A real tokenizer may split the text differently.

- Prompt, positions 1–6: `notice / Thu / 6 / pm / question / answer:`
- Target, positions 7–9: `Thu / 6 / pm`

Training processes all nine positions together. Position 6 predicts the first answer token. It can see “Thu” at position 2. Can it also see the identical “Thu” at position 7?

Use a model width of 8, two heads and a batch of one. Give the shapes of Q and the attention scores. Then write the sixth row for one head in NumPy. Its first six scaled scores are `[0, ln 3, 0, 0, 0, 0]`.

**Test it:** Set the seventh score to 1000. The weight on the second token must stay the same.

<details markdown="1">
<summary>Would zeroing future scores work?</summary>

Each head gets four dimensions. Q and K both have shape `[1, 2, 9, 4]`. Multiplying Q by the transpose of K over its last two axes gives `[1, 2, 9, 9]`. Divide by √4. Each row is a query position; each column is a position it might read.

Row 6 can read through column 6, including itself. A causal mask sets the last three scores to negative infinity before softmax. Exponentiating gives 1, 3, 1, 1, 1, 1 and three zeros. The second token gets **3/8** of the weight.

If you fill with zero instead, each masked score contributes exp(0) = 1. Future tokens take 3/11 between them and the second token gets just 3/11. The model can peek at the answer during training.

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

Mask first, then subtract the largest visible score. Otherwise that hidden 1000 could make every visible exponential underflow to zero.

</details>

[Walk through multi-head attention](../00-foundations/core/multi-head-attention.en.md#3-apply-softmax-to-every-row) · [Pick the visible cells](self-check.en.md#practice-note-0b4d171a9eb6f957)

## Where does the first loss come from? {#loss}

Keep the same nine positions. In supervised fine-tuning (SFT), we ignore prompt labels. A teammate also drops the first six rows of model output. Which word does the model miss out on learning?

Draw three arrows from output positions to target tokens. The conditional probabilities assigned to the correct tokens are 0.5, 0.25 and 0.5. What’s the mean cross-entropy?

<details markdown="1">
<summary>Check the arrows for a one-token shift</summary>

- Position 6, “answer:”, predicts “Thu” at 7.
- Position 7 reads the correct “Thu” and predicts “6” at 8.
- Position 8 reads “6” and predicts “pm” at 9.

Feeding the correct history during training is called teacher forcing. Drop output 6 and you lose the prediction of the first answer token. We’re not training an end token here, so output 9 doesn’t count.

The whole answer has conditional probability 0.5 × 0.25 × 0.5 = 1/16. Add the negative log probabilities and divide by three: **ln(16) / 3 ≈ 0.924**. The hour was hardest to predict and contributes the most loss.

The attention mask controls **what the model can read**. The label mask controls **which predictions count**. We don’t train the model to repeat the prompt, but it still needs to read it. If the training API shifts labels internally, don’t shift them again.

</details>

[Inspect a labeled sequence](../05-post-training/sft-and-its-ceiling.en.md#mask-example) · [Spot the shift in a chat](self-check.en.md#practice-note-c8319af95f23eeb1)

## Would a lower temperature help? {#sampling}

At inference time the model chooses its own first token. Say the only options are Friday at 0.6, Thursday at 0.3 and Wednesday at 0.1. With top-p set to 0.8, how likely is it to start with Thursday?

Now lower the temperature from 1 to 0.5 before applying the same top-p cutoff. **Make a prediction first: will you see Thursday more often?**

<details markdown="1">
<summary>The same two words survive. Why do the odds change?</summary>

At temperature 1, start with the most likely token. Its probability of 0.6 falls short, but adding 0.3 takes us past the cutoff. Normalize over Friday and Thursday. Thursday gets 0.3 / 0.9 = **1/3**.

Halving the temperature doubles the logits. Equivalently, square the probabilities and renormalize. The weights are now in the ratio 36 : 9 : 1. Friday gets 36/46, just under 0.8, so again we keep the first two. Thursday gets only 9 / 45 = **1/5**.

Lower temperature favors the front-runner. This time that’s the old date. Greedy decoding would get it wrong every time.

</details>

[See how sampling works](../00-foundations/core/decoding.en.md#top-p-nucleus-sampling-truncate-by-cumulative-probability) · [Check your top-p calculation](self-check.en.md#practice-note-d241444d7acb860a)

## What can you train with the data you have? {#training}

You’ve checked the prompts and the same mistake keeps turning up across events. The assistant should answer when it has evidence and ask for clarification when it doesn’t. How would you use each of these datasets?

1. Editors wrote good answers, including what to ask when the time is missing.
2. For the same notice, a reviewer preferred “Thu 6 pm” to “Friday”.
3. A reliable calendar lets you score fresh answers from the model.

**Follow-up:** If all four samples for a question say Friday, can a comparison within that group teach the model to prefer Thursday?

<details markdown="1">
<summary>Compare demonstrations, preferences and a grader</summary>

With demonstrations, start with SFT. Vary the event and date so the model learns to use the evidence rather than developing a taste for Thursdays.

With paired preferences, direct preference optimization (DPO) compares how much the policy favors the chosen answer over the rejected one, relative to a reference model. Train on the recorded pairs without sampling fresh answers at each step.

With a reliable grader, sample from the current policy and use the scores to update it. PPO typically uses a critic to estimate the expected return from a state. GRPO commonly compares each answer with the group mean for the same question.

Score a correct answer 1 and a wrong one 0. Subtracting the mean from `[1, 0, 1, 0]` gives `[0.5, -0.5, 0.5, -0.5]`. Four wrong answers give four zeros after centering. That reward alone supplies no relative signal. Check whether the model ever samples a good answer and whether the grader accidentally accepts “not Thu 6 pm”.

</details>

[Compare PPO and GRPO](../05-post-training/deep-rl/methods-map.en.md#policy-update) · [Examine a DPO pair](../05-post-training/deep-rl/methods-map.en.md#dpo-pair) · [Calculate the odds of a mixed group](self-check.en.md#practice-note-21287dcc95a3bda8)

## Only 55 of 100 answers pass. What would you fix? {#evaluation}

Replay questions about notices held out of training. Count only cases that passed every preceding stage. Of 100 questions, 80 retrieved the update, 70 kept the evidence in the prompt, 60 gave a supported answer and 55 also included the full time.

A teammate wants to fix the last stage. **How many more cases could you recover just by filling in missing times?** If you had half a day for one experiment, what would you replace and what would you hold fixed?

<details markdown="1">
<summary>Account for all 45 misses</summary>

Retrieval missed 20. Prompt assembly lost 10. Another 10 ignored evidence in the prompt. Five got the day right but left out the hour. Fixing just those five takes you from 55 to **60** at best.

Insert the correct notice for the 20 retrieval misses. Keep the model, decoding settings and grading rules fixed. If 12 now pass, you know what supplying the right evidence rescued on that subset. A real retriever change still needs a full replay: it might lose notices the old one found.

Make a second copy of each notice with just the deadline removed. Ask the same question about each pair. Count correct answers when the date is present and invented dates when it’s missing. The second test catches an assistant that always says “Thu 6 pm”.

</details>

[Follow the evaluation stages](../07-evaluation/evaluation-stack.en.md#3-how-do-100-questions-turn-80-into-55) · [Find where the score dropped](self-check.en.md#practice-note-3418ba8a4d6f0c13)

**Close the answers and give a one-minute explanation:** Where did Friday come from, which trace supports your diagnosis, and how would you show the fix worked?

The answer is right now. But why did it take so long to see “Thu”? Follow the same nine positions through [inference and serving](inference-serving.en.md).
