# Design 04: retrieval, fine-tuning or RL — which gap are you closing?

[中文](choose-the-fix.md) · **English**

> Original exercise · No internal company documents.

## Define the task {#define-the-task}

The event assistant from [Design 02](rag.en.md) has been running for a week. Its log has three failures. Each one reads as "the model got it wrong", but each is a different gap, and each has a different cheapest fix.

- **A. A fact that changes.** "When does registration close?" The assistant said Friday. Yesterday's notice moved it to Thursday at 6 pm, and the deadline has moved twice this week.
- **B. A behaviour you can show.** The answers are right, but a third of them bury the deadline in a paragraph. The team wants the date first, then the notice it came from: "Thursday 6 pm · notice v2". Writing 300 good replies by hand would take an afternoon.
- **C. An outcome you can check.** "Move me to the Sunday session." The assistant has to check seats, cancel Saturday, book Sunday and confirm. No single reply is the right one, but the end state is easy to check: one seat on Sunday, none on Saturday. In 20 tries the assistant gets there twice.

<!-- widget:choice-case -->

## Where each fix lands {#where-each-fix-lands}

All three change what the model does, but in different places. Retrieval changes what the model reads for this one request. Fine-tuning and RL change the weights, so they apply to every later request. Fine-tuning learns from replies someone wrote; RL learns from scores on the model's own attempts.

<!-- widget:fix-map -->

So A goes to retrieval, B to fine-tuning, and C to RL. But only after a cheaper fix fails.

## Try the cheap fix first {#try-the-cheap-fix-first}

Before any training, change the prompt or the tools and run the same test set. B may only need one line: "Start with the deadline, then the notice." If 97 of 100 replies come out right, stop there.

Then ask, in this order:

1. Is the missing piece a fact that changes, needs a source, or differs by reader? **Retrieval.**
2. Is it a behaviour you can show in examples, and will it hold for months? **Fine-tuning.**
3. Is it an outcome you can check but not write down, and does the model reach it at least sometimes? **RL.**

## Two numbers that decide it {#two-numbers-that-decide-it}

**Retrieval is paid on every request.** Three passages of 400 tokens add 1,200 prompt tokens. At 50,000 questions a day, that is 60 million extra prompt tokens a day. Fine-tuning the deadline into the weights would save them, but it moved twice this week. You would train twice a week and still have no source to cite.

**RL needs some successes to learn from.** Methods such as GRPO sample a group of attempts and compare them. If every attempt in a group fails, they all score the same, and the group teaches nothing. With success rate $p$ per attempt, a group of 8 has at least one success with probability

$$1-(1-p)^8.$$

For C, $p = 2/20 = 0.1$, so $1 - 0.9^8 \approx 0.57$: 43% of the groups carry no signal. At $p = 0.02$, only 15% of groups would carry one. First fine-tune on a few written examples of the four steps, then run RL.

## Combine them {#combine-them}

Real systems often use more than one. Retrieval supplies the deadline, and a light fine-tune teaches the model to put it first, cite the notice and say "I don't know" when no notice covers the question. For C, fine-tuning teaches the steps and RL makes them reliable. What you shouldn't do is train the deadline into the weights.

## Evaluate each gap {#evaluate-each-gap}

Keep one small test set per failure. For A: questions asked at different times, so the right version changes. For B: replies to read for the layout. For C: seat moves, scored by checking the bookings afterwards. Run all three after every change. A fine-tune for B can break C.

## Challenge the design {#challenge-the-design}

<details><summary>Why not fine-tune on every notice and drop retrieval?</summary><p>The next change needs another training run, and the model can't say which notice it used. Readers can't open a source, and a revoked notice stays in the weights.</p></details>

<details><summary>Why not RL for the layout in B?</summary><p>You can show the layout directly, so supervised examples are cheaper and more direct. A reward for "deadline first" is also easy to game, for example by putting any date first.</p></details>

<details><summary>Retrieval found notice v2, but the answer still said Friday. Now what?</summary><p>Check the prompt. If v2 is in it and the answer ignores it, the gap is in generation. A small fine-tune on answering from the given notice can help; more retrieval won't.</p></details>

Foundations: [RAG with evidence](../../04-search/rag-evidence.en.md) · [SFT and its ceiling](../../05-post-training/sft-and-its-ceiling.en.md) · [verifiable rewards](../../05-post-training/verifiable-rewards.en.md). This is a design to discuss, not the only answer.
