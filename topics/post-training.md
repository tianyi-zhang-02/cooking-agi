# 后训练与强化学习

**中文** · [English](post-training.en.md)

**第一次读，先看训练时到底拿到了什么：**

1. [给模型看一份好回答](../05-post-training/sft-and-its-ceiling.md)：监督微调（SFT）让模型学着这样答。没写进示范的东西，它从哪里学？
2. [让人从两份回答里挑一份](../05-post-training/where-preferences-come-from.md)：知道人更喜欢哪份，和知道它为什么好，是两回事。
3. [同一道乘法题，四个回答](../05-post-training/after-ppo.md#_2)：PPO 对照价值模型的预期，GRPO 对照同组的其他回答；离线 DPO 只拿其中一对，看标注把哪份排在前面。

想接着手算，可以选一个问题：[PPO 在哪一步截断比率？](../05-post-training/rlhf/ppo-clipping.md#worked-update) 或者 [DPO 的损失降了，偏好回答本身的概率一定会升吗？](../05-post-training/after-ppo.md#dpo-example) 下面的完整目录也保留了经典强化学习和训练实现，不必先读完它们再回来看这道题。

<!-- widget:topic-index -->
