# Seq2Seq：编码与生成

**中文** · [English](seq2seq.en.md)

> 阅读时间：约 10 分钟 · 最近审阅：2026-10

“明天见”翻成英语是 “See you tomorrow”。中文一开头就说了时间，英文却把它留到最后。序列到序列模型（Seq2Seq）怎么处理这种语序变化？编码器（encoder）先读原文，解码器（decoder）再一个词元一个词元地写出译文。

等解码器写完 `See you`，它还能回头看见句首的“明天”吗？这取决于编码器留下了什么。

## 先建立整体结构 {#_1}

<!-- path:step -->

输入（source）和输出（target）长度不必相同。编码器读完原文，解码器根据原文的表示和已经写出的内容，一次预测一个 token，直到生成结束符或达到长度上限。翻译、摘要和问答都可以这样做。

## 固定长度向量形成信息瓶颈 {#_2}

<!-- path:step -->

$$h_1,\ldots,h_S = \text{Encoder}(x_1,\ldots,x_S), \qquad c = h_S$$

$$s_t = \text{Decoder}(y_{t-1}, s_{t-1}, c), \qquad p(y_t)=\text{softmax}(W s_t)$$

输入有 $S$ 个位置，输出有 $T$ 步，二者不必相等。每一步，解码器都给出词表上的概率分布。上式的 $p(y_t)$ 是简写，完整写法是 $p(y_t\mid x_{1:S},y_{<t})$。

注意 $c=h_S$ 没有下标 $t$。按上面的写法，生成 `See` 和 `tomorrow` 时，解码器拿到的是**同一个** $c$。另一种常见写法只在开始时用它初始化解码器。Sutskever 等（2014）和下面的反转实验用的是后一种。

固定向量的限制在于：生成开始后，decoder 不能再单独读取某个输入位置。这会增加保留细节的难度，但不是说固定向量遇到长句就一定失败。[Sutskever 等（2014），§2](https://arxiv.org/html/1409.3215v3)介绍了经典 LSTM encoder–decoder；具体效果仍取决于训练和任务。

## Attention 按需读取 Encoder states {#attention-encoder-states}

<!-- path:step -->

不必只把最后一个状态交给 decoder。保存各个输入位置的 encoder state，生成每个 token 时，重新算一组读取权重：

$$e_{tj}=\text{score}(s_{t-1},h_j), \qquad \alpha_{tj}=\text{softmax}_j(e_{tj})$$

$$c_t = \sum_j \alpha_{tj}h_j$$

$c_t$ 每一步都可以不同，不再要求一个不变的向量承担整个输出序列的信息需求。早期 RNN attention 的具体做法见 [Bahdanau 等，§3.1](https://arxiv.org/html/1409.0473v7)。它按权重混合状态，不是必须只选一个词。

还是翻译这句话。假设编码器留下三个状态 $h_1=(1,0), h_2=(0,1), h_3=(1,1)$。第三个状态的两个分量都是 1，分给它的权重会同时加到两个坐标上：

| 生成步骤 | 读三个位置的权重 | 第一个坐标 | 第二个坐标 | 读出的向量 |
| --- | --- | --- | --- | --- |
| $t$ | `0.1, 0.7, 0.2` | 0.1 + 0.2 | 0.7 + 0.2 | `(0.3, 0.9)` |
| $t+1$ | `0.6, 0.1, 0.3` | 0.6 + 0.3 | 0.1 + 0.3 | `(0.9, 0.4)` |

变的是读法，三个状态没变。坐标和权重都是为了手算设的，不代表词义真有这两个维度。权重加起来是 1，分的是对**输入位置**的注意力，不是预测输出词的概率。仅看权重，也无法证明模型因为什么做出这个预测。

```mermaid
flowchart TB
    X["输入 token"] --> E["编码状态<br/>h₁ … hₛ"]
    E --> A["Attention<br/>由 decoder 状态查询"]
    A --> D["Decoder"]
    D --> Y["下一个 token"]
    Y -. "生成时反馈" .-> D
```

## 训练技巧：Teacher forcing {#teacher-forcing}

<!-- path:step -->

训练第 $t$ 步时，decoder 输入真实的 $y_{t-1}$；生成时，它只能输入自己刚预测的 $\hat y_{t-1}$。

训练损失是：

$$\mathcal{L} = -\sum_{t=1}^{T}\log p_\theta(y_t \mid y_{<t}, x)$$

训练时可以知道完整正确前缀，推理时错误会进入后续上下文并继续传播。这种 train–inference mismatch 常被称为 exposure bias。机器人模仿学习里也有同一个问题，误差会沿轨迹累积，见[模仿学习](../../13-embodied/robot-learning/imitation.md)。

把目标设成 `9, 4, 7, EOS`，右移一位后，decoder 的输入和监督目标这样配对：

| 步骤 | teacher forcing 输入 | 要预测的 token |
| --- | --- | --- |
| 1 | BOS | 9 |
| 2 | 9 | 4 |
| 3 | 4 | 7 |
| 4 | 7 | EOS |

如果生成时第 2 步错误地输出了 `5`，第 3 步收到的就是 `5`，而不是表里的 `4`。模型在正确前缀下的 loss 很低，不代表接着自己的错误输出还能生成正确答案。评估时要另做自由生成（free-running generation），同时看逐 token 正确率和整段是否全对。

## 训练与生成的输入分布不同 {#_3}

<!-- path:step -->

| 概念 | 训练 | 推理 |
| --- | --- | --- |
| decoder 输入 | 真实前缀右移一位 | 自己生成的前缀 |
| 时间步计算 | RNN 仍需串行 | 串行 |
| 终止 | 目标末尾有 EOS | 生成 EOS 或达到长度上限 |

Beam search 只改变推理时怎样保留候选序列，不改变模型训练目标。

## 仍未解决的问题：递归计算无法并行 {#_4}

<!-- path:step -->

- encoder / decoder 里的 RNN 无法按时间并行；
- 任意两位置之间的信息路径仍可能很长；
- attention 提供了动态读取，但 recurrent state 仍限制时间维的并行。

Attention 在 Transformer 之前就已经用于 Seq2Seq。原始 Transformer 不再依靠 RNN 的逐步状态更新，而是用 attention 在位置之间交换信息，配合逐位置计算。

## 实验：学习序列反转 {#_5}

<!-- path:optional -->

运行 [`../code/sequence_torch.py`](../code/sequence_torch.py) 的 `--task reverse`，先看**不带 attention** 的基线：encoder 的最终状态初始化 decoder，生成过程中不再读取 encoder 的逐位置状态。

这份最小脚本固定输入和输出都为 7 个 token，按已知长度停止，没有训练 EOS；日志中的 `same_batch_greedy_accuracy` 是刚训练过的批次上的逐 token 正确率，不是独立验证集指标。它能帮你读懂 teacher forcing 与自回归生成的不同，但不能拿来证明可变长度泛化或 attention 对齐。

[`../code/vanilla_demo.py`](../code/vanilla_demo.py) 则演示带 cross-attention 的 Transformer，包含变长输入、padding 与 EOS。两份脚本的任务细节和训练预算不同，不能直接把打印分数当成公平对比。想比较架构，先统一数据、预算和评估协议，再检查自由生成；attention 图只是额外观察，不是正确性证据。

## 自检 {#_6}

<div class="taste-check">
  <strong>试着把这三件事讲给没学过的人：</strong>
  <ol>
    <li>为什么 source 和 target 长度不一样也没关系？ <span class="qa-given">题设：输入有 $n$ 个 token，目标有 $m$ 个，隐藏层宽度是 $d$。先看不带注意力的编码器和解码器，说明是谁决定何时停止生成。</span></li>
    <li>attention 相比固定 context vector，究竟放松了哪个假设？</li>
    <li>teacher forcing 为什么让训练容易，却在生成时带来 exposure bias？</li>
  </ol>
</div>

## 继续阅读 {#_7}

进入 [Vanilla Transformer](vanilla-transformer.md)，看 self-attention 怎样让 encoder 和 decoder 内部都可以并行训练。

## 快速学习：Seq2Seq 的瓶颈怎样催生 Attention {#seq2seq-attention}

<details class="interview" markdown="1">
<summary>Encoder–Decoder 主线、teacher forcing 与 exposure bias</summary>

**快速记忆**：Encoder 先编码输入，Decoder 再逐步生成输出。早期做法把整段输入压成一个向量，长句容易丢信息；attention 让 Decoder 每一步都能重新查看 Encoder 的各个状态，挑出当前需要的信息。

**参考回答**

> 经典 Seq2Seq 把 Encoder 的最终状态交给 Decoder，作为生成输出的依据。但输入再长，也得挤进一个固定长度的向量。Attention 改成每一步都用当前 query 去匹配 Encoder 的全部状态，按权重读取信息。训练时，teacher forcing 给的是正确的前文；生成时，模型接着自己已经生成的内容往下写。这种差异就是 exposure bias 的来源。

<details markdown="1">
<summary><b>深挖</b>：Attention 解决了什么，又没解决什么？</summary>

它缓解信息瓶颈并改善对齐，却没有移除 decoder 的时间递归：第 $t$ 个 target token 仍依赖前面生成结果，训练与推理前缀分布也仍不同。Transformer 后来并行化的是训练期的序列计算，不是自回归生成本身。

</details>
</details>
