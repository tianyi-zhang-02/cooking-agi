# Post-training and RL

[中文](post-training.md) · **English**

**Start with the data the model actually gets to see:**

1. [Give it a good answer to imitate.](../05-post-training/sft-and-its-ceiling.en.md) What does supervised fine-tuning (SFT) teach, and what if the demonstrations leave something out?
2. [Ask someone to choose between two answers.](../05-post-training/where-preferences-come-from.en.md) Knowing which answer they preferred isn't the same as knowing why.
3. [Try four answers to one multiplication problem.](../05-post-training/after-ppo.en.md#build-intuition-with-one-problem) PPO compares each result with the critic's prediction. GRPO compares it with its peers. Offline DPO takes a labeled pair instead.

For a closer look, [work through a clipped PPO update](../05-post-training/rlhf/ppo-clipping.en.md#worked-update), or [check whether a lower DPO loss means the preferred answer got more likely](../05-post-training/after-ppo.en.md#dpo-example). The full directory includes classic RL and training infrastructure; neither is a prerequisite for trying the example.

<!-- widget:topic-index -->
