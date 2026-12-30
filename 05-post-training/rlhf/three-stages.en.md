# RLHF: three stages and four models

[中文](three-stages.md) · **English**

> Reading time: ~3 min · Last reviewed: 2026-10

As a child you learned brush writing in three steps. First you traced over the copybook's characters, stroke by stroke. Later the teacher set two of your sheets side by side and circled the better one in red. Later still, with too many sheets to mark, the teacher had a classmate who had seen plenty of those circles score your sheets first, and you practiced by their scores. **If your tracing was already close, why bother with the next two steps?**

![Three cards: trace the copybook, which teaches nothing beyond the book; compare, with the teacher circling the better of two sheets and giving no scores; then a classmate scores the teacher's way, an 8 on top: quick, but fallible](../assets/scene-red-circles.en.svg)

Tracing only teaches the characters in the copybook; it can't show you a character the book doesn't have, or how to rescue a stroke that went wrong. Circling the better sheet needs no account of what each is worth, just a comparison, so the teacher marks quickly and stays consistent. After seeing plenty of circles, the classmate has a rough idea of what the teacher likes and can score sheet after sheet, so you can write new characters and improve by the score. But the classmate isn't the teacher: if they only look at how thick the strokes are, your strokes will just keep getting thicker.

Training a model works the same way. To teach a model to summarize a long email in three sentences, we can first show it good summaries, then train a reward model on people's comparisons of two summaries, and finally let it write new summaries and learn from the reward model's feedback. These roughly correspond to the three stages of classic RLHF.

Step through the figure or read on. This page describes a common PPO-style pipeline; other post-training methods need not retain every stage.

<!-- widget:tx-rlhf -->

<span id="the-three-stages"></span>

## Demonstrations, comparisons, then new attempts

**SFT: learn from a demonstration.** Each example pairs an email with a suitable three-sentence summary. The model learns to produce that output from the input. A useful starting policy makes worthwhile samples easier to obtain later; if even occasional success is hard to sample, RL may struggle for signal too.

**Reward modeling: learn to compare.** Now pair the same email with two summaries. One preserves the deadline; the other reads smoothly but omits it. An annotator prefers the first. From comparisons like this, a model learns to predict preferences without requiring people to assign an absolute score to every sentence.

**RL: generate new attempts.** The Actor writes a summary, the reward model scores it, and the policy updates from that feedback. This adds an active attempt: training evaluates what the current model writes, rather than only imitating summaries already in the dataset.

> The brush-writing analogy covers one thing: imitate first, then learn to compare, then write on your own and improve by a learned score. Tracing corresponds to SFT, the teacher's circles to people's comparisons of two summaries, the classmate to the reward model that learns to score from those comparisons, and practicing by the score to RL. It leaves out two things. The RL stage has more than two roles: the table in the next section adds the Critic and the Reference. The Reference is like the copybook kept at hand, a reminder not to drift too far; the Critic has no counterpart here. And the reward model is usually frozen at this stage, as if the classmate stopped learning from the teacher, so whatever the classmate misjudges, the writer keeps drifting toward.

<details markdown="1">
<summary>How can “the first is better” train a numerical score?</summary>

A common choice is a Bradley–Terry preference model. With preferred answer $y_w$ and alternative $y_l$, its training loss is:

$$
\mathcal L(\phi)=-\mathbb E_{(x,y_w,y_l)}\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big).
$$

It favors a higher score for the preferred answer. The loss directly uses the **score difference**: adding 10 to both scores leaves it unchanged. An individual score is therefore not a fixed unit of satisfaction; comparisons across prompts, domains, or versions require checking scale and calibration.

</details>

<span id="the-four-models-and-which-two-actually-train"></span>

## Who does what during the RL stage?

The Actor writes the summary. The Reward Model evaluates the completed result, the Critic estimates the return expected from continuing a prefix, and the Reference retains the anchor behavior.

| Model | Common starting point | Updated at this stage? | Role |
|---|---|---|---|
| Actor | SFT model | Yes | Generates answers; the model we want to improve |
| Critic | Pretrained backbone with a value head; may start from the reward model | Yes | Estimates state value to help construct advantages |
| Reward Model | Model trained in the preceding stage | Usually frozen | Scores completed answers |
| Reference | Copy of the SFT model | Usually frozen | Provides the KL anchor |

This setup primarily updates the Actor and Critic. Actor and Reference can start with identical weights; the Actor then trains while the Reference stays put.

These are roles, not a memory budget. Shared backbones, caching, sharding, and offloading change the resident weights required. See [InstructGPT](https://arxiv.org/abs/2203.02155) for a public pipeline, or continue with [Reference and Critic](reference-and-critic.en.md) to separate their roles.
