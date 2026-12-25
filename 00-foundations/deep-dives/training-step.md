# 语言模型的一次训练究竟做了什么

**中文** · [English](training-step.en.md)

> 阅读时间：约 6 分钟 · 最近审阅：2026-10

顾客打了「两杯冰」，点单框应该补什么？[上次算注意力](../core/multi-head-attention.md)时，那个 75% 只表示某个头给「两杯」的权重。这次我们看模型最后给「拿铁」分了多少概率，再拿小票核对。

## 猜「拿铁」时，应该看哪一行？ {#coffee-order}

<!-- path:step -->

假设完整订单是 `两杯 | 冰 | 拿铁 | 外带`。每一段算一个 token。「两杯冰」是顾客已经输入的部分，我们只给后面两次补全打分。拿张纸把「拿铁」和「外带」都盖住，先猜第一个词。

<!-- widget:coffee-receipt -->

<details markdown="1">
<summary>把小票从左往右揭开，一次只看一个新词</summary>

读完「冰」，先猜「拿铁」。等核对完，再把小票上真正写的「拿铁」给模型看，让它猜「外带」。即使上一步猜成了「美式」，训练时这里给的仍是「拿铁」。这种用真实前文训练的做法叫 **teacher forcing**。

<div class="compact-table" markdown="1">

| 读到 | 要猜 | 给正确答案的概率 |
| --- | --- | --- |
| 冰 | 拿铁 | 0.50 |
| 拿铁 | 外带 | 0.25 |

</div>

先看第二行。模型给正确答案的概率更低，应该扣更多分。**交叉熵**（cross-entropy）把正确答案的概率 $p$ 换成 $-\ln p$。没学过对数也可以先记住：概率为 1 时损失是 0，概率越小，损失越大。

两次损失分别约为 0.693 和 1.386，平均是 **1.040**。分母是 2，因为只给两个目标计分。这里直接用未舍入的值求平均：

$$
\begin{aligned}
L&=\frac{-\ln(0.5)-\ln(0.25)}{2}\\
 &\approx 1.040.
\end{aligned}
$$

</details>

**知道错了，怎么改？** 先只看「拿铁」这一项。模型在词表里给每个候选词打一个原始分数（logit），再用 softmax 换成概率。对这一次预测，正确词的分数越高，损失就越低。

<details markdown="1">
<summary>从 0.50 算到一次参数更新</summary>

这次「拿铁」的概率是 0.50，目标是 1。用[前面推过的公式](../from-linear-to-neural.md#transformer_1)，单次交叉熵对这个分数的梯度就是 $0.50-1=-0.50$。两次取平均，这一项贡献 $-0.25$。

假如有个参数只给这一个分数加偏置，学习率取 0.1，用普通梯度下降，它会增加 $0.1\times0.25=0.025$。加的是**分数**，不是把概率直接加到 0.525。真实模型的参数常常在多个位置共享，更新前还得把其他位置传回来的梯度一起算上。

</details>

现在把小票上的「拿铁」盖住。能说清为什么要看「冰」这一行，以及不计分的「两杯冰」为什么还得保留，就可以去看[顾客真正在打字时，模型怎么接着往下写](kv-cache-and-inference.md)。

下面把这两次预测放回训练代码。第一次读可以先对照表格看 `labels`（答案）和 `mask`（哪些位置生效）。想复习模型结构可以看 [Decoder-only](../core/decoder-only.md)，想比较训练和生成可以看[语言模型目标](language-model-objective.md)。

## 先把预测位置对齐

<!-- path:step -->

把刚才的「两杯冰」换成一个问题，把要补的内容缩成一个答案。再加上开头（BOS）、分隔符（SEP）、结束（EOS）和补齐位置（PAD）。这次连结束符也计分，模型才有机会练习在哪里停。

用虚构序列 `[BOS, 问题, SEP, 答案, EOS, PAD]`，这里只把每个词当成一个教学 token。位置 2 的 `SEP` 处输出预测位置 3 的 `答案`，不是预测它自己。

| 输入位置 | 当前 token | 应预测的下一个 token | answer-only 计分 |
| --- | --- | --- | --- |
| 0 | BOS | 问题 | 否 |
| 1 | 问题 | SEP | 否 |
| 2 | SEP | 答案 | 是 |
| 3 | 答案 | EOS | 是 |
| 4 | EOS | PAD | 否 |

所以手写 loss 时，`logits[:, :-1]` 对齐 `input_ids[:, 1:]`。loss mask 按 token 位置标出哪些 token 是计分目标（本例为 `[0, 0, 0, 1, 1, 0]`，即 `答案` 和 `EOS`），同样取 `[:, 1:]`，得到 `[0, 0, 1, 1, 0]`，正好对上表中各行。如果框架的模型已经在内部 shift，就不要再 shift 一次；先查实际实现。[Hugging Face 的 causal LM 教程](https://huggingface.co/docs/transformers/tasks/language_modeling)展示了一种由模型负责对齐的用法。

## 三种 mask 不做同一件事

<!-- path:step -->

- **Causal mask**：每个位置只能看自己和前面的 token，不能看后面的。
- **Padding mask**：无效的补齐位置不应作为有效上下文。
- **Loss mask**：哪些目标位置计入训练目标。

问题不计 loss，**不代表模型看不到问题**。答案的预测仍然依赖它；共享参数也仍可能通过这条计算路径得到梯度。

将独立样本 pack 在同一序列里时，还要决定是否隔离样本间的 attention。EOS 是一个 token，本身不等于隔离墙；如果要求样本互不影响，必须显式设置边界。

## 一个 batch 经过的 5 步

<!-- path:step -->

```mermaid
flowchart TD
    A["Token IDs + attention / loss masks"] --> B["Forward：B × T × V logits"]
    B --> C["对齐下一位置，计算有效 token 的 CE"]
    C --> D["Backward：累积参数梯度"]
    D --> E["Optimizer step：更新可训练参数"]
    E --> F["清理梯度，进入下一步"]
```

图里的 $B$ 是一次放进来的序列数，$T$ 是补齐后的长度，$V$ 是词表大小。每个位置给出 $V$ 个分数。调用交叉熵损失函数时直接传 logits，别先做一次 softmax。把刚才的两次打分推广到 $M$ 个有效目标，按 token 平均的损失是：

$$L=\frac{1}{M}\sum_{b,t}m_{b,t}\left[-\log p_\theta(x_{b,t}\mid x_{b,<t})\right],\qquad M=\sum_{b,t}m_{b,t}.$$

这里 $m_{b,t}$ 标的是**目标位置**。全是无效目标的 batch 不能除以 0；应明确跳过或报错。框架的 `ignore_index` 和 reduction 语义见 [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/main/generated/torch.nn.CrossEntropyLoss.html)。

<span id="token-mean"></span>

## Batch 变大，究竟哪里变了

<!-- path:step -->

<!-- path:result -->

假设两个 microbatch 分别有 2 和 8 个有效 token，平均 loss 分别是 1 和 3。直接平均两个数得 2；按全部 token 平均是 $(2\times1+8\times3)/10=2.6$。它们不是同一个训练目标。

因此 gradient accumulation 不只是在循环里多调几次 backward。如果想等价于大 batch 的 token 平均，要按有效 token 总数归一化；框架或分布式实现还可能做额外的平均，需要一起核对。`backward()` 累加梯度，`optimizer.step()` 才更新参数，不要把前者次数当成更新次数。

## 同一条计算链，怎样区分 pretraining 和 SFT

<!-- path:optional -->

| 设置 | 数据与计分方式 | 不能直接推出 |
| --- | --- | --- |
| Causal pretraining | 从文本序列预测后续有效 token | 模型自然就会遵循指令 |
| Answer-only SFT | 问题作为上下文，通常只对助手答案计分 | 所有 SFT 工具都用相同 mask |
| 视觉指令 SFT | 再加入视觉条件，对目标答案计分 | 加了图片就保证模型使用它 |

比较的是训练设置，不是三种互斥的网络结构。SFT 也可以选择 full-sequence loss，关键是把实际目标写清楚。

## 先做这些小检查

<!-- path:optional -->

配套[实验文件](../code/multimodal_math.py)实现了纯 Python 的 masked next-token loss；测试会检查 padding 不改变结果、shift 是否正确，以及可选的 PyTorch 结果一致性。

```bash
python -m unittest discover -s site/tests -p 'test_multimodal_math.py'
```

此外，可以让一个真实的小模型先过拟合极小 batch，检查梯度是否有限、预期模块是否更新；再在不重叠的验证数据上看 loss 和任务表现。小 batch 能记住只能证明训练链基本通了，不能证明泛化。

想看这条训练链怎样接上图片输入，可以读[视觉语言模型](../../03-multimodal-learning/vision-to-language.md)，区分“加了哪个输入”和“改变了哪个目标”；训练路线的下一篇是[多 token 预测](multi-token-prediction.md)。
