# 预训练：从数据走到一次可靠的更新

**中文** · [English](README.en.md)

两条天气记录各读各的，不拿前一条猜后一条的开头，一共留下八个预测目标。显存不够，想把它们分两次算：每次反向传播各占一半，可以吗？如果希望每个 **token** 分量相同，就不能这么算。

## 先把单卡上的一小步弄清楚

<span id="weather-update"></span>

拿 `rain stops EOS` 和 `wind from the west at noon EOS` 来算。两条记录的第一个词都只提供上下文，EOS 是最后一个目标。假设短记录两个目标的 loss **加起来**是 4，长记录六个目标的 loss 加起来是 6。这是为算例设的数，不是看一眼文本就能知道的。

按有效 token 计算，平均 loss 是 $(4+6)/(2+6)=1.25$。如果先分别求平均，再平均这两个数，就会得到 $(2+1)/2=1.5$。数据没有变，每个 token 在目标里占的权重却变了。梯度累积、多卡训练和 padding 都会把这个小问题带回来。

如果每条记录单独占一个 microbatch，反向传播用的是各自的**平均** loss，就分别乘 2/8 和 6/8 再累积梯度；用的是各自的**总** loss，就都除以八。两次反向传播后只更新一次参数。若各乘 1/2，优化的就是「每条记录一样重要」，而不是「每个词一样重要」。[一次参数更新](../../00-foundations/deep-dives/training-step.md#token-mean)里可以接着看 backward 和 optimizer step 分别做了什么。

想回头查一步？看[下一个词怎么预测](../../00-foundations/deep-dives/language-model-objective.md)，能找出标签的位置；看[拼接算例](../../00-foundations/deep-dives/pretraining-pipeline.md#weather-pack)，能解释为什么只算八项。如果还没写过训练循环，可以先跑 [PyTorch 的两样本练习](../../00-foundations/pytorch/README.md)。

想试试让模型一次多预测几个词，再读[多 token 预测](../../00-foundations/deep-dives/multi-token-prediction.md)：预测头有没有越过文档结尾？输入里会不会提前出现答案？如果遇到的是梯度不稳或验证效果差，可以分别查[初始化](../../00-foundations/deep-dives/activation-and-initialization.md)、[优化器](../../00-foundations/deep-dives/optimizers.md)和[训练诊断](../../00-foundations/deep-dives/generalization.md)。

## 然后才是精度、显存与多卡

这些优化不是同一层的事。BF16 改变数字怎样表示；重算改变哪些中间量要保存；FSDP 改变状态放在哪张卡；TP 则拆开一次矩阵计算。它们都可能“省显存”，但不是互相替代的开关。

<details markdown="1">
<summary>排查 NaN、显存不足和多卡训练</summary>

| 遇到的现象 | 先检查 | 接着读 |
| --- | --- | --- |
| loss 出现 Inf / NaN | 数值范围、缩放与梯度裁剪顺序 | [精度与显存](../../00-foundations/deep-dives/precision-and-memory.md) |
| 权重能放下，反向却 OOM | 激活、优化器状态、临时张量、序列长度 | [精度与显存](../../00-foundations/deep-dives/precision-and-memory.md) |
| 增加卡数后结果对不上 | 数据分片、有效 token 数、同步与随机性 | [多卡训练](../../06-systems/distributed-training.md) |
| 利用率高，吞吐却不理想 | 有效 token 吞吐、重算、通信与等待 | [多卡训练](../../06-systems/distributed-training.md) · [MFU 怎么算](../../12-infra/performance.md#mfu) |

</details>

第一次看多卡，先在总览里分清 DDP、FSDP、TP、PP 就够了。想进一步弄懂“同一层到底怎么拆”，再读[两张卡算一层 FFN](../../06-systems/tensor-parallel.md)：从 `[2, −1]` 算到 `[9, 6]`，然后跟着输入梯度看通信在哪里发生，不需要先记住所有框架的参数名。

分清数据并行与模型并行后，再读[DDP、FSDP2 与训练框架](../../06-systems/training-frameworks.md)：跟着一次参数聚合和梯度更新，看看状态分片省了什么、又为什么可能更慢。文中也解释了 Trainer、Accelerate、NeMo RL 和生成引擎分别负责哪一层的工作。

## 本章目录

<!-- widget:study-atlas -->

## 怎样用起来

先用固定的小 batch 跑通前向、反向与更新，保存参数变化；然后只改一个条件，例如累积步数或精度。比较输出、梯度与一次更新是否在合理容差内一致，之后再扩大规模。

手算数字用于检查机制，不是硬件性能报告。实际显存和速度还要记录模型版本、序列长度、有效 batch、dtype、硬件与计时边界。

下一步可以读 [SFT 与后训练](../../05-post-training/README.md)，或者转到[生成与推理](../inference/README.md)。
