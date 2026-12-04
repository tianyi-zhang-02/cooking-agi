# 预训练与扩展

**中文** · [English](pretraining.en.md)

**第一次读，先跟两条天气记录走完一次训练更新。**

1. [下一个词由哪个位置预测？](../00-foundations/deep-dives/language-model-objective.md) 读到 `rain`，模型要预测的是 `stops`，不是把 `rain` 抄一遍。训练时有参考文本，生成时没有。
2. [两条记录拼在一起，算几次预测？](../00-foundations/deep-dives/pretraining-pipeline.md#weather-pack) 同样十个 token，连续读可以算九项；如果两条记录互不相干，就只算八项。差的是哪一项？
3. [同一个 batch，为什么会报出两个 loss？](../learn/pretraining/README.md#weather-update) 短记录有两个预测目标，长记录有六个。按 token 平均是 1.25，按记录平均却是 1.5。

准备自己写训练循环，可以接着看[一次参数更新](../00-foundations/deep-dives/training-step.md#token-mean)。如果关心的是固定算力下该选更大模型还是更多数据，直接跳到[计算预算](../00-foundations/scaling/compute-optimal.md)就好。

<!-- widget:topic-index -->
