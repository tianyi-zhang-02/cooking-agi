# 多头注意力（MHA）：从公式到实现

**中文** · [English](multi-head-attention.en.md)

两个位置分别带来向量 `[2, 0]` 和 `[0, 4]`。从第一个取四分之三，从第二个取四分之一，相加就是 `[1.5, 1]`。注意力（attention）也这样取值，区别在于这两个比例不是人定的，而是根据当前输入算出来的。多头注意力（MHA）让不同的头各算一组比例。

第一次读，跟着[一行分数](#1-token)算到[多头合并](#5)就好。想对照不同做法，看[同一段输入在各个头里怎么读](#compare-heads)；准备动手写，再去[对照库实现](#_6)和[检查带缓存的 mask](#cached-causal-mask)。

<span id="_1"></span>

## 核心计算：匹配并聚合信息 {#_2}

每个位置用自己的**查询向量（query）**与各位置的**键向量（key）**计算匹配程度。匹配分数越高，对应的**值向量（value）**在输出中所占的权重就越大。最后得到的是这些 value 的加权平均。

多头会使用不同的投影，各算一份加权结果，再拼起来。有些头可能学到位置邻近或指代关系，但这些分工不是预先指定的，也不保证每个头都对应一个人能命名的功能。

## Attention Matrix 表示什么 {#attention-matrix}

这里先讲 self-attention：$Q$、$K$、$V$ 来自同一个输入 $X$ 的三组可学习线性投影。Cross-attention 则可以从另一条序列取 K/V，详见[原版 Transformer](vanilla-transformer.md)。

$$
\begin{gathered}
Q=XW_Q\\
K=XW_K\\
V=XW_V
\end{gathered}
$$

它们不是三个单独的维度，也没有人为规定好的语义。本例令 $d_v=d_k$：序列有 $T$ 个 token 时，$Q,K,V$ 都是 $(T,d_k)$；一般情况下 V 的宽度可以不同。公式赋予了它们不同的**计算角色**：Q/K 用来算权重，V 是之后被加权汇总的向量。

完整计算只有下面五步。

### 1. 每两个 token 算一个标量分数 {#1-token}

$$
S=\frac{QK^\top}{\sqrt{d_k}},\qquad
S_{ij}=\frac{\mathbf q_i^\top\mathbf k_j}{\sqrt{d_k}}
$$

$S$ 的形状是 $(T,T)$，这就是 attention score matrix。第 $i$ 行表示“当前位置 $i$ 想从哪里取信息”，第 $j$ 列表示“候选来源位置 $j$”。其中每个格子 $S_{ij}$ 只是一个标量；**这里还没有使用 $V$**。

### 2. Decoder-only 模型先把未来位置遮住 {#2-decoder-only}

GPT 在位置 $i$ 预测下一个 token 时，只允许使用位置 $i$ 及其左边的信息。因果 mask 写成：

$$
M_{ij}=
\begin{cases}
0, & j\le i\\
-\infty, & j>i
\end{cases}
$$

三个 token 的分数矩阵会变成：

$$
S+M=
\begin{bmatrix}
s_{11} & -\infty & -\infty\\
s_{21} & s_{22} & -\infty\\
s_{31} & s_{32} & s_{33}
\end{bmatrix}
$$

mask 并不限制模型只看前一个 token：它能看到**自己和之前的所有 token**，只是看不到未来。训练时所有位置会并行计算；如果不遮住右上角，前面的位置就能直接读取后面的正确答案，训练目标会发生信息泄漏。双向 encoder 通常没有 causal mask，但仍可能使用 padding mask。

### 3. 对每一行做 softmax {#3-softmax}

$$
\begin{gathered}
A=\operatorname{softmax}_{j}(S+M)
\end{gathered}
$$

Softmax 沿列索引 $j$ 进行，因此每一行满足：

$$
\sum_j A_{ij}=1
$$

由于 $e^{-\infty}=0$，被 mask 的位置权重为 0。这里要求每行至少有一个允许的位置，且允许位置的分数有限；整行都屏蔽时，普通 softmax 没有有效的归一化分母，不能指望它自动返回全零。$A$ 才是 attention weight matrix：第 $i$ 行给出了当前位置从允许位置各取多少信息。

### 4. 用这一行权重汇总所有 value {#4-value}

$$
O=AV,\qquad
\mathbf o_i=\sum_j A_{ij}\mathbf v_j
$$

$QK^\top$ 给出匹配分数，遮住不该看的位置、做完 softmax，才得到权重。一个格子里只有一个数，整行乘上 $V$ 却能得到一个向量：它有 $d_v$ 个分量，在这个例子里恰好等于 $d_k$。

### 5. 多个头各算一套，再合并 {#5}

每个头都有自己的投影、score matrix 和 attention weights，因此可以学到不同的匹配方式。所有头的输出先拼接，再经过 $W_O$ 投影回模型维度。

拿 1 条有 4 个 token 的输入试一下：模型宽度取 8，拆成 2 个头，每头 4 维。每组投影从 `[1, 4, 8]` 拆头并交换轴，得到 `[1, 2, 4, 4]`（批次、头、位置、特征）。每个头算一张 4 × 4 的权重表，是因为有 4 个位置，不是因为每头恰好有 4 个特征。把输入换成 3 个 token，权重表就变成 3 × 3，每头输出仍是 4 维；拼回去，每个位置还是 8 维。

整条数据流可以压缩成一句：

$$
\begin{gathered}
S=QK^\top/\sqrt{d_k},\\
A=\operatorname{softmax}_{\rm row}(S+M),\\
O=AV.
\end{gathered}
$$

再看开头的 `[1.5, 1]`：`[0.75, 0.25]` 是 $A$ 的一行，`[2, 0]` 和 `[0, 4]` 是 $V$ 的两行。把第二个位置遮住，权重就变成 `[1, 0]`，结果也随之变成 `[2, 0]`。

> MHA 里的 softmax 确实提供了非线性，但它主要在 token 维度上决定“和谁通信”。FFN 的激活函数则在每个 token 的特征维度上做非线性变换；两者作用不同。

## 单个头在算什么 {#_3}

$$
\begin{gathered}
\text{Attention}(Q,K,V)\\
= \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\end{gathered}
$$

拆到单个 query $\mathbf{q}_i$ 看：

$$
\begin{gathered}
s_{ij}=\mathbf q_i^\top\mathbf k_j/\sqrt{d_k},\\
\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_{j\prime}\exp(s_{ij\prime})},\\
\mathbf o_i=\sum_j\alpha_{ij}\mathbf v_j.
\end{gathered}
$$

在没有 attention dropout 时，每行权重非负且和为 1，所以**单个头在输出投影 $W_O$ 之前的结果**是 value 的凸组合。开头的 `[1.5, 1]` 就是一个例子。别把这个结论套到整个 Transformer block：dropout、输出投影和残差连接都会改变它；权重本身也随输入变化，并不是固定的平均。

## 为什么除以 $\sqrt{d_k}$ {#sqrtd_k}

先看它改变了什么。假设一个头的维度为 64，某个 query 对两个 key 的点积分数是 `[8, −8]`：

| 怎么处理分数 | 送进 softmax 的值 | 两个位置分到的权重 |
| --- | --- | --- |
| 不缩放 | `[8, −8]` | 约 `[0.9999999, 0.0000001]` |
| 除以 $\sqrt{64}=8$ | `[1, −1]` | 约 `[0.881, 0.119]` |
| 只减去最大值 | `[0, −16]` | 与第一行相同 |

不缩放时，几乎全部权重都落在第一个位置上。缩放以后，第二个位置还能参与输出。**缩放要防的是：仅仅因为维度变大，softmax 就过早变得很尖；权重并不是越平均越好。**

这里要分清两件事：除以一个正数会改变分数差，也会改变权重；减去同一个数不改变分数差，只是让指数运算更稳。`[1000, 1000]` 仍然应该得到 `[0.5, 0.5]`，不能笼统地说“输入大就会饱和”。

<!-- widget:step-sqrt-dk -->

<details markdown="1">
<summary>为什么恰好是平方根？把方差算一遍</summary>

用一个简化假设：$q_1,\ldots,q_{d_k},k_1,\ldots,k_{d_k}$ **全部相互独立**，每个分量均值为 0、方差为 1。先看一项：

$$
\begin{gathered}
\mathbb E[q_i k_i]=0,\\
\mathbb E[q_i^2]\mathbb E[k_i^2]=1,\\
\operatorname{Var}(q_i k_i)=1.
\end{gathered}
$$

不同项之间的协方差为 0，所以相加后：

$$
\begin{aligned}
\operatorname{Var}(q^\top k)&=d_k,\\
\operatorname{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right)&=1.
\end{aligned}
$$

维度为 64 时，未缩放点积的标准差是 8。除以 8，标准差回到 1；如果除以 64，方差反而变成 $1/64$。我们是在调整随机波动的尺度，不是在对 64 项求平均。

这也是 [Transformer 原论文 §3.2.1](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1) 中缩放的出发点。但真实模型的 Q/K 是学出来的，不保证一直满足这些假设。比如令 $q=k$，即使各分量均值为 0、方差为 1，$q^\top k$ 的期望也会变成 $d_k$，不再是 0。只说“每个分量方差为 1”还不够。

</details>

<details markdown="1">
<summary>权重太尖，为什么会影响梯度？</summary>

记 softmax 输出为 $\alpha$，对输入分数 $z$ 的导数是：

$$
\frac{\partial\alpha_i}{\partial z_j}=\alpha_i(\delta_{ij}-\alpha_j).
$$

只有两个位置时，$\partial\alpha_1/\partial z_1=\alpha_1(1-\alpha_1)$。权重为 0.5 时，这一项是 0.25；接近 1 时，它就接近 0。若 value 和后续传来的梯度有界，经由 attention 权重传回分数的梯度会变小。

这里说的是 **attention 这条梯度路径**，不是“整个网络没有梯度了”。它也不能直接套到分类头的 softmax + cross-entropy：后者对 logits 的梯度是“预测概率减标签”，自信地预测错了，梯度未必小。

</details>

手写时用 **head dimension $d_k$**，不是整个模型的 $d_\text{model}$。如果模型还有 QK normalization 或可学习的温度，要以它的实际公式为准；缩放能缓解一个问题，不是训练稳定性的保证。

### 手写反向：另一个位置的梯度也要算进去 {#softmax-backward}

两个位置各分到一半权重：$\alpha=(0.5,0.5)$。如果 loss 只取第一个权重，增加第一个分数会让 loss 上升；增加第二个分数会抢走第一个位置的权重，让 loss 下降。因此，对两个分数的梯度是 $(0.25,-0.25)$，而不是 $(0.25,0)$。

<details markdown="1">
<summary>把这一行写成通用的 backward</summary>

令 $g_i=\partial\ell/\partial\alpha_i$，表示后续计算传回每个权重的梯度。把前面的 Jacobian 乘上它，得到：

$$
\frac{\partial\ell}{\partial z_j}
=\alpha_j\left(g_j-\sum_i\alpha_i g_i\right).
$$

`g * alpha * (1 - alpha)` 只留下对角项，漏了位置之间的影响。[FlashAttention Appendix B.2](https://arxiv.org/html/2205.14135v2#A2.SS2)也用完整的 softmax backward 推导注意力梯度；下面的 NumPy 例子只算一行、没有 Dropout，不是 FlashAttention kernel。

```python
import numpy as np

def softmax_backward(probabilities, upstream):
    weighted_mean = np.sum(probabilities * upstream, axis=-1, keepdims=True)
    return probabilities * (upstream - weighted_mean)

probabilities = np.array([0.5, 0.5])
assert np.allclose(softmax_backward(probabilities, np.array([1.0, 0.0])),
                   [0.25, -0.25])
assert np.allclose(softmax_backward(probabilities, np.ones(2)), [0.0, 0.0])
```

第二个检查很容易记：若 loss 是所有权重之和，它始终等于 1，梯度当然是 0。只乘对角项会误算成 $(0.25,0.25)$。输入必须是沿同一轴归一化的权重，且与 upstream 同形；全 mask 行仍不在这个例子的定义范围内。

</details>

## 为什么使用多头：目的不是增加维度 {#_4}

$$
\begin{gathered}
\text{head}_i=\\
\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V),\\
\operatorname{MultiHead}=\\
\operatorname{Concat}(\text{head}_1,\ldots,\text{head}_h)W^O.
\end{gathered}
$$

单头对所有 value 通道只用一套注意力权重。把固定宽度拆成 $h$ 个头，可以在相近的投影和矩阵乘法成本下得到多套这样的关系；不过分别保存各头的注意力矩阵、启动各自的 kernel，也可能带来额外开销。下面三点说明其中的取舍。

<div class="bilingual-note bilingual-intro">
  <span>逐概念双语 · CONCEPT-BY-CONCEPT</span>
  <p>下面三张卡默认中文；点 <strong>English ↻</strong> 可在原位置查看完整英文。</p>
</div>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 1. 多头的核心：多套注意力关系 {#1}

假设 $d_{\text{model}}=512$。一个完整维度的单头会计算

$$
\begin{gathered}
A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{512}}\right)\\
O=AV.
\end{gathered}
$$

关键限制在于所有 value 通道共享同一套注意力矩阵 $A$，和“512 维够不够”关系不大。处理
“小明把书送给小红，因为她很喜欢阅读”中的“她”时，模型可能同时需要追踪指代、
语法依赖、语义角色和局部邻近；单头必须把这些关系压进一套分布。

多头让第 $i$ 个头学习自己的投影和权重：

$$
\begin{gathered}
Q_i=XW_i^Q\\
K_i=XW_i^K\\
V_i=XW_i^V,
\end{gathered}
$$

$$
A_i=\operatorname{softmax}\!\left(\frac{Q_iK_i^\top}{\sqrt{d_k}}\right).
$$

于是模型得到 $A_1,\ldots,A_h$ 多套读取方式。某些头可能偏向指代，另一些偏向
邻近或语法，但这些职责不是人工指定的，也可能彼此重叠。更准确的结论是：
**不同特征可以使用不同的注意力权重，不必全部共享一套分布。**

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">1. The core purpose: multiple attention relations</div>

Suppose $d_{\text{model}}=512$. One full-width attention head computes

$$
\begin{gathered}
A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{512}}\right)\\
O=AV.
\end{gathered}
$$

The main limitation is not that 512 dimensions are insufficient. It is that every
value channel shares the same attention matrix $A$. Resolving “she” in “Xiao Ming gave the book to Xiao Hong because she loves reading” may require
coreference, syntactic dependency, semantic role, and local-neighborhood signals at
the same time; one head must compress all of them into one distribution.

Head $i$ instead learns its own projections and weights:

$$
\begin{gathered}
Q_i=XW_i^Q\\
K_i=XW_i^K\\
V_i=XW_i^V,
\end{gathered}
$$

$$
A_i=\operatorname{softmax}\!\left(\frac{Q_iK_i^\top}{\sqrt{d_k}}\right).
$$

The model therefore obtains $A_1,\ldots,A_h$: several ways to read the sequence.
Some heads may emphasize coreference, locality, or syntax, but those jobs are not
assigned by hand and can overlap. The precise advantage is that **different feature
groups can use different attention weights instead of sharing one distribution.**

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 2. 拆分维度是在控制预算 {#2}

原版使用 $d_{\text{model}}=512,h=8$，通常令

$$
d_k=d_v=\frac{512}{8}=64,
$$

所以 $8\times64=512$。如果 8 个头都保留完整 512 维，参数和计算会大幅增长；
把总宽度拆开，才能在接近单头的预算下得到 8 套关系。

单头完整投影有

$$
W_Q,W_K,W_V\in\mathbb{R}^{512\times512}.
$$

多头每组投影是 $512\times64$，8 组合计仍为

$$
8\times(512\times64)=512\times512.
$$

因此标准 MHA 的 Q/K/V 和输出投影总参数量约为 $4d_{\text{model}}^2$，与头数本身
无关。对 Q、K、V 中的每一种投影，可以用一次大矩阵乘法同时得到所有头，再 reshape
并 transpose 成 `(B, H, T, d_head)`，无需顺序执行 8 次小投影。本页代码分别计算
Q、K、V，因此这一阶段是三次投影，并不是拆头后整个 MHA 只剩一次 GEMM。

自注意力中三者使用同一输入 $X$，还可以拼接权重，把 QKV 投影融合成一次 GEMM：
$X[W_Q\;W_K\;W_V]=[XW_Q\;XW_K\;XW_V]$，再拆出 Q、K、V。输出投影 $W_O$
仍是单独的运算；是否融合 QKV 是实现选择，不是多头拆分本身保证的性质。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">2. Splitting dimensions controls the budget</div>

The original model uses $d_{\text{model}}=512$ and $h=8$, usually with

$$
d_k=d_v=\frac{512}{8}=64,
$$

so $8\times64=512$. Giving all eight heads the full 512 dimensions would multiply
parameters and compute. Splitting a fixed total width yields eight attention
relations at roughly the budget of one full-width head.

A full-width projection has

$$
W_Q,W_K,W_V\in\mathbb{R}^{512\times512}.
$$

Eight $512\times64$ head projections contain the same total number of elements:

$$
8\times(512\times64)=512\times512.
$$

Standard MHA therefore has about $4d_{\text{model}}^2$ parameters across Q, K, V,
and the output projection, independent of head count. For each of Q, K, and V, one
large matrix multiplication can produce all heads, followed by a reshape and transpose
to `(B, H, T, d_head)`, rather than eight small projections in sequence. This page's
code computes Q, K, and V separately: three projections at this stage, not one GEMM
for the entire MHA operation.

In self-attention, all three share the input $X$, so their weights can also be concatenated
to fuse QKV projection into one GEMM: $X[W_Q\;W_K\;W_V]=[XW_Q\;XW_K\;XW_V]$.
The result is then split into Q, K, and V. The output projection $W_O$ remains a separate
operation; QKV fusion is an implementation choice, not a consequence of splitting heads.

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 3. 表达能力不等于泛化保证 {#3}

多头首先增加的是表达能力：它允许多种 token 关系、匹配函数和上下文摘要并存。
更好的表示有时会改善模型在未见数据上的表现，但使用多头并不自动保证更好的泛化能力
（generalization）。

头数过多时可能出现每头维度太小、多个头功能重复、参数利用率低，甚至过拟合。
实践中经常可以剪掉部分头而几乎不损失性能。所以：

**多头的用处是在相近成本下获得多套注意力关系，总维度并没有变大。**

“不同表示子空间”也不要过度解释。每个头确实有独立参数，因此可以学习不同匹配
函数；但拿多义词“苹果”来说，“某个头一定负责公司义、另一个一定负责水果义”并不是预先设计或必然
可解释的事实。要说某个头承担某项功能，得做因果干预，例如 IOI 任务里对具体头的激活修补，见[电路分析](../../11-frontier/interpretability/circuits.md)。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">3. Expressivity is not a generalization guarantee</div>

Multi-head attention primarily increases expressivity: several token relations,
matching functions, and contextual summaries can coexist. Better representations may
improve performance on unseen data, but using multiple heads does not guarantee
better generalization.

Too many heads can make each head too narrow, create redundant attention patterns,
waste capacity, or contribute to overfitting. In practice, some heads can often be
pruned with little quality loss. Therefore:

**Multi-head attention provides several attention relations at similar cost while keeping the total width unchanged.**

“Different representation subspaces” also needs care. Independent parameters let heads
learn different matching functions. They do not guarantee that, for an ambiguous word
such as “apple,” one head handles the company and another handles the fruit. Those roles
are neither assigned in advance nor necessarily interpretable. A claim that a head performs
a particular function needs a causal test, such as patching specific heads on the IOI task;
see [circuits](../../11-frontier/interpretability/circuits.md).

</div>
</section>

## 换一种 attention，究竟换了什么？ {#compare-heads}

先固定一件事：同一层 decoder，已经读了 4 个 token，现在要读第 5 个。它有 8 个 query 头，每个 key、value 都是 64 维。只改 K/V 的共享方式，看看这一层每多留一个 token，要多存多少个数：

| 做法 | 8 个 query 头怎样取 K/V？ | 每 token 新增的缓存元素 |
| --- | --- | ---: |
| MHA | 各用各的一对 K/V | 8 × 2 × 64 = 1,024 |
| 分组查询（GQA） | 每 4 个头共享一对，共 2 对 | 2 × 2 × 64 = 256 |
| 多查询（MQA） | 8 个头共用一对 | 1 × 2 × 64 = 128 |

这里数的是**单条序列、单层的元素**，不是字节，也不是整台机器的峰值显存。共享 K/V 不等于共享注意力权重：同一组里的两个 query 仍可能一个偏向第 1 个词，一个偏向第 4 个词。[GQA 原论文](https://aclanthology.org/2023.emnlp-main.298/)

再改另一个条件。如果第 5 个位置只许看最近 3 个（含自己），它就看第 3、4、5 个位置；这是**滑动窗口**，改的是能看多远。换成 [FlashAttention](https://arxiv.org/abs/2205.14135) 则是换一种分块计算方式，少读写显存，并不自动缩短窗口。这几种做法可以组合，不是从低级到高级的排名。想把参数拨一拨，看缓存数字怎样变，可以打开 [Transformer Lab](../transformer-lab.md#tx-kv-heads)；想看代码逐步从 MHA 变成 GQA、再到 MLA，读[同一个 attention 的五种写法](../../learn/ml-exercises/attention-ladder.md)。

## 从零实现时最容易错的六处 {#_5}

实现时先检查这六处，比盯着最终 loss 猜原因更直接：

| # | 坑 | 正确做法 |
| --- | --- | --- |
| 1 | reshape 顺序 | `view(B,T,H,dh).transpose(1,2)`，**不是** `view(B,H,T,dh)` |
| 2 | mask 时机 | 通常在 softmax 前屏蔽；之后只置零、不重新归一化，不等价 |
| 3 | mask 的值 | 将禁止位置设为 $-\infty$；把 logit 设为 0 仍会分到权重，给它加 0 则什么也没改变 |
| 4 | softmax 数值稳定 | 先减去每行最大值 |
| 5 | 除的维度 | $\sqrt{d_\text{head}}$，不是 $\sqrt{d_\text{model}}$ |
| 6 | 合头 | `transpose(1,2).contiguous().view(...)`；也可用 `reshape`，它必要时会复制。不能假设转置后的 strides 仍适合 `view` |

**第 1 条为什么必须这样。** 投影输出是 `(B, T, d_model)`，其中 `d_model` 这一维是 $h$ 个头**首尾相接**排列的。所以要先把最后一维拆成 `(H, dh)`，再把 `H` 挪到前面。直接 `view(B,H,T,dh)` 会把时间维与头维的数据混在一起：输出形状虽然符合预期，各位置和各头对应的数值却错位了，而且不会报错。

**用两个分数检查 mask。** `[0, 0]` 的 softmax 是 `[0.5, 0.5]`。只允许第一个位置时，先屏蔽得到 `[1, 0]`；softmax 后只置零得到 `[0.5, 0]`，输出就缩小了。如果再除以剩余权重之和，数学上也能得到 `[1, 0]`，但有限精度下可能遇到剩余权重下溢，所以通常在 softmax 前屏蔽。下面的教学代码会拒绝整行被屏蔽的输入，而不是悄悄产生 NaN。

网页版会在下面「从零实现」和「调包」的代码旁，用同样的编号标出这六处。

## 实验：让手写版本与库实现对上 {#_6}

<details class="code-drop" markdown="1">
<summary><b>从零实现</b> · 纯 NumPy，不依赖任何框架</summary>

先把 Q/K/V、mask 和拆头并头写通。下面的 softmax 与完整脚本一样，至少用 FP32 计算并返回概率，避免长序列的 FP16 求和溢出；允许用负无穷屏蔽位置，但拒绝 NaN、正无穷和全屏蔽行。

<!-- code fold="5-15: 转成至少 FP32，拒绝非实数、NaN、+inf 和全屏蔽行" mark="41:1 26:2,3 16:4 24:5 47:6" -->
```python
import numpy as np

def softmax(logits, axis=-1):
    values = np.asarray(logits)
    if values.dtype.kind not in "biuf":
        raise ValueError("Expected real logits")
    converted = values.astype(np.result_type(values.dtype, np.float32), copy=False)
    if values.dtype.kind in "iu" and any(
            int(original) != int(floating) for original, floating in zip(values.flat, converted.flat)):
        raise ValueError("Integer logits must be exactly representable in the computation dtype")
    values = converted
    if np.any(np.isnan(values) | np.isposinf(values)):
        raise ValueError("Logits must be finite or -inf for masked positions")
    if np.any(np.all(np.isneginf(values), axis=axis)):
        raise ValueError("Each query must have at least one allowed key")
    shifted = values - np.max(values, axis=axis, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=axis, keepdims=True)


def attention(q, k, v, mask=None):
    """q,k,v: (B, H, T, d_head)   mask: True = 屏蔽"""
    d = q.shape[-1]
    scores = q @ k.swapaxes(-2, -1) / np.sqrt(d)      # (B, H, Tq, Tk)
    if mask is not None:
        scores = np.where(mask, -np.inf, scores)      # softmax 之前
    w = softmax(scores, axis=-1)
    return w @ v, w

class MultiHeadAttention:
    def __init__(self, d_model, n_head, seed=0):
        assert d_model % n_head == 0
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(d_model)
        self.n_head, self.d_head = n_head, d_model // n_head
        self.Wq, self.Wk, self.Wv, self.Wo = (
            rng.uniform(-s, s, (d_model, d_model)) for _ in range(4))

    def split(self, x):                               # (B,T,C) -> (B,H,T,dh)
        b, t, _ = x.shape
        return x.reshape(b, t, self.n_head, self.d_head).transpose(0, 2, 1, 3)

    def __call__(self, x, mask=None):
        q, k, v = self.split(x @ self.Wq), self.split(x @ self.Wk), self.split(x @ self.Wv)
        out, w = attention(q, k, v, mask)
        b, h, t, dh = out.shape
        out = out.transpose(0, 2, 1, 3).reshape(b, t, h * dh)   # 合头
        return out @ self.Wo, w

def causal_mask(t):
    return np.triu(np.ones((t, t), dtype=bool), k=1)  # 严格上三角 = 未来
```

完整可运行版本（含形状打印和自检）：[`../code/attention_numpy.py`](../code/attention_numpy.py)

</details>

<details class="code-drop" markdown="1">
<summary><b>调包</b> · PyTorch，工程里实际会写的样子</summary>

<!-- code mark="15:1 20:2,3 18:5 25:6" -->
```python
import math, torch, torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, bias=False):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head, self.d_head = n_head, d_model // n_head
        self.wq = nn.Linear(d_model, d_model, bias=bias)
        self.wk = nn.Linear(d_model, d_model, bias=bias)
        self.wv = nn.Linear(d_model, d_model, bias=bias)
        self.wo = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        split = lambda p: p(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        q, k, v = split(self.wq), split(self.wk), split(self.wv)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if mask is not None:
            att = att.masked_fill(mask, float("-inf"))
        if torch.isneginf(att).all(dim=-1).any():
            raise ValueError("Each query must have at least one allowed key")
        att = att.softmax(dim=-1)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)   # 合头
        return self.wo(y), att

def causal_mask(t, device=None):
    return torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1)
```

</details>

<details class="code-drop" markdown="1">
<summary><b>SDPA</b> · 换成库函数，布尔 mask 里的 True 还表示屏蔽吗？</summary>

改用 SDPA 时，**mask 也要一起迁移**。这里的布尔 mask 用 `True` 表示屏蔽，而 PyTorch SDPA 用 `True` 表示允许（2.14 文档，2026-10 核对），方向正好相反。已有合法 mask、且只需要输出时，核心调用是：

```python
import torch.nn.functional as F

output = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=None if mask is None else ~mask,
    dropout_p=0.0,
)
```

这行返回每个头的输出，不返回 attention weights；后面仍要合头和做输出投影。是否采用融合 kernel 取决于设备、dtype 和输入条件，不是调用这个 API 就一定运行 FlashAttention。教学实现里的逐行检查便于定位错误，不是性能优化。接口细节见 [PyTorch 2.14 SDPA](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html)。

</details>

[`../code/attention_torch.py`](../code/attention_torch.py) 把**四种实现**跑在同一组权重上并互相对答案：

```
  from-scratch vs F.scaled_dot_product_attention : 1.19e-07
  from-scratch vs nn.MultiheadAttention          : 1.19e-07
  every attention row sums to 1                  : 1.19e-07
  weight on any future position                  : 0.00e+00
  from-scratch torch vs pure NumPy              : 1.19e-07
```

能让从零实现的版本和 `nn.MultiheadAttention` 对上，比仅仅「能跑」更重要。对不上时定位差异，本身就是有效的调试练习。`nn.MultiheadAttention` 把 $W_Q, W_K, W_V$ 存成一个拼接的 `in_proj_weight`，而 `nn.Linear` 存的是 $(out, in)$，因此搬到 NumPy 时需要转置。

但一次输出相同，还不能说明迁移完了。可以按下面的顺序查：

| 检查什么 | 一个容易漏掉的地方 |
| --- | --- |
| 参数是否相同 | 开了 `bias=True`，就要同时复制 Q/K/V 和输出投影的 bias；只搬权重不是同一个模型 |
| 数值条件是否相同 | 库模块也要用相同的 device、dtype；先用 CPU float64 排查，再检查实际精度下的误差 |
| 可见位置是否相同 | 本例和 `nn.MultiheadAttention` 的布尔 mask 都是 `True` 表示屏蔽，SDPA 正好相反 |
| 梯度是否相同 | 用相同的标量 loss 比较输入梯度；共享参数的手写与 SDPA 路径还要比较参数梯度 |

完整脚本中的 `library_version` 会新建一个模块并复制参数，只用于对照；它的参数梯度不会回到原来的 `mha`。仓库测试在三条 PyTorch 路径上覆盖了 bias、float32 / float64、逐头 mask 和梯度检查；NumPy 对照仍是无 bias 的小例子。这里都关闭 dropout，不是速度或显存测试。接口约定见 [PyTorch 2.14 MultiheadAttention](https://docs.pytorch.org/docs/2.14/generated/torch.nn.MultiheadAttention.html)。

同一个 attention 再往下改：causal、GQA、MLA 各只改几行，每一步都和上一步对答案，见[同一个 attention 的五种写法](../../learn/ml-exercises/attention-ladder.md)。

## 接上 KV cache，mask 要从哪里开始？ {#cached-causal-mask}

前面画的是正方形：5 个 query 对 5 个 key。接上缓存后，假设已经有位置 0、1、2，现在一次追加位置 3、4。只计算两个新 query，但它们要读 5 个 key。

因果关系没有变，仍然是“不能看未来”。变的是**query 的第 0 行，现在代表位置 3**，不是整段文本的位置 0。

| 新 query 的位置 | key 0 | key 1 | key 2 | key 3 | key 4 |
| --- | --- | --- | --- | --- | --- |
| 3 | 可读 | 可读 | 可读 | 可读 | 屏蔽 |
| 4 | 可读 | 可读 | 可读 | 可读 | 可读 |

用一组小数字检查：令所有 Q/K 分数为 0，五个 value 分别为 `[10, 20, 30, 40, 50]`。每个 query 对允许的位置取平均，就能直接看出 mask 是否错位。

<figure class="worked-update worked-update--pairs" lang="zh-CN" id="cached-mask-output">
  <figcaption>接上缓存后，行号不再等于文本位置。</figcaption>
  <ol>
    <li><small>按实际位置对齐</small><strong>25，然后 30</strong><span>位置 3 读前四项，位置 4 读全部五项。</span></li>
    <li><small>误用左上角下三角</small><strong>10，然后 15</strong><span>两行只读到第一项、前两项，漏掉了本来可用的历史。</span></li>
  </ol>
</figure>

截至 PyTorch 2.14（2026-10 核对文档），`F.scaled_dot_product_attention(..., is_causal=True)` 对非方阵采用**左上角对齐**，不会根据 KV 长度自动推断 query 在末尾。这里用实际位置构造 `attn_mask`，不同时传 `is_causal=True`。这是这个 API 的约定，不是说所有 attention kernel 都采用同一种对齐方式。[SDPA 文档](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html)

<details class="code-drop" markdown="1">
<summary>用 PyTorch 算出这四个数</summary>

```python
import torch
import torch.nn.functional as F

def cached_attention_example():
    query = torch.zeros(1, 1, 2, 2, dtype=torch.float64)
    key = torch.zeros(1, 1, 5, 2, dtype=torch.float64)
    value = torch.tensor([10., 20., 30., 40., 50.], dtype=torch.float64)
    value = value.view(1, 1, 5, 1)
    query_positions = torch.tensor([3, 4])
    key_positions = torch.arange(5)
    allowed = key_positions[None, :] <= query_positions[:, None]
    aligned = F.scaled_dot_product_attention(
        query, key, value, attn_mask=allowed, dropout_p=0.0,
    )
    upper_left = F.scaled_dot_product_attention(
        query, key, value, is_causal=True, dropout_p=0.0,
    )
    return aligned, upper_left, allowed

aligned, upper_left, allowed = cached_attention_example()
torch.testing.assert_close(aligned.flatten(), torch.tensor([25., 30.], dtype=torch.float64))
torch.testing.assert_close(upper_left.flatten(), torch.tensor([10., 15.], dtype=torch.float64))
print(aligned.flatten().tolist(), upper_left.flatten().tolist())
```

</details>

如果只追加位置 4 一个 query，且传入的五个 key 全都有效，就没有未来位置需要挡住，可以不加 causal mask。**有 padding、滑动窗口或批内长度不同，就不能直接照搬这个简化。** 还要记得，functional SDPA 的 dropout 由 `dropout_p` 控制，外层调用 `eval()` 不会替它把这个参数改成 0。

上面的数字只检验 mask，不是完整 decoder。完整模型还要检查 RoPE 位置、缓存身份，以及缓存前后的 logits 是否一致，见 [KV cache](../deep-dives/kv-cache-and-inference.md)。

## 常见问题 {#_7}

<details class="interview" markdown="1">
<summary>多头注意力有多少参数？</summary>

四个 $d_\text{model} \times d_\text{model}$ 矩阵，$4d^2$（不含 bias）。和**头数无关**——切头只是把同样的参数重新分组。

</details>

<details class="interview" markdown="1">
<summary>时间和显存复杂度是多少？</summary>

设 batch 大小为 B、模型宽度为 d。包含投影的时间复杂度是 $O(BTd^2+BT^2d)$；显式保存各头注意力矩阵需要 $O(BhT^2)$ 空间。FlashAttention 通过分块避免把完整注意力矩阵写入显存，但 dense attention 的二次计算量并没有因此消失，其他激活、KV 和参数也仍占空间。

</details>

<details class="interview" markdown="1">
<summary>Q 和 K 为什么用两个不同的矩阵，不能共享？</summary>

可以共享，但会限制匹配函数。在本节没有额外位置变换的 self-attention 中，若 Q=K，原始分数 $QQ^\top$ 对称；逐行 softmax 的分母不同，最终权重却不一定对称。分开的投影允许两个方向连原始分数都不同；不要把“分数对称”说成“注意力权重对称”。

令 $Q=K$，先不加 mask 或额外的位置偏置。所有向量都一样，每行的分数就都一样，权重均匀；向量两两正交且范数相同，对角分数最高，但它与其他分数的差距要足够大，权重矩阵才接近单位矩阵。一般情况下比的是点积，不保证某个位置只看自己。

还要注意，这些内部坐标并不唯一。对任意可逆矩阵 $R$，令 $Q'=QR$、$K'=KR^{-\top}$，仍有 $Q'K'^\top=QK^\top$：换一套内部基，功能完全不变。所以孤立地解释 $W_Q$ 的某个元素通常没有意义，有意义的是整个投影实现的函数和它对输出的因果作用。

</details>

<details class="interview" markdown="1">
<summary>V 为什么不参与打分？</summary>

分开投影让匹配特征与传递的内容可以不同。例如匹配时更看重实体类型，读出时还要保留具体属性。Q/K/V 都来自输入，所以内容本来就会影响分数；让 V 参与打分也不一定退化；标准结构只是选择把这两种计算角色分开。

</details>

<details class="interview" markdown="1">
<summary>多头会不会退化成一个头？</summary>

部分头可能冗余。[Head pruning 的研究](https://arxiv.org/abs/1905.10650)在一些模型和任务上删除了部分头，而性能变化不大。但不能推成任何模型都能直接删掉大部分头：剪哪些、是否微调、在哪些数据上验证，都影响结果。

</details>

<details class="interview" markdown="1">
<summary>mask 为什么要在 softmax 之前加？填 0 行不行？</summary>

给禁止位置的 logit 加 0 不会屏蔽它；把 logit 设成 0 也仍有 $e^0=1$ 的未归一化权重。softmax 前设成 $-\infty$ 才把它从分母里去掉。softmax 后置零再重新归一化，在非空有效支持集上数学等价，但仅置零不等价，数值稳定性也更难处理。

</details>

## 自检 {#_8}

<div class="taste-check">
  <strong>如果真的理解了，你应该能解释：</strong>
  <ol>
    <li>不看代码，写出缩放点积注意力，并用两个分数说明“先 mask”和“softmax 后只置零”的区别。</li>
    <li>为什么除的是 $\sqrt{d_\text{head}}$ 而不是 $\sqrt{d_\text{model}}$？不除会怎样？</li>
    <li><code>view(B,T,H,dh).transpose(1,2)</code> 和 <code>view(B,H,T,dh)</code> 的结果差在哪？为什么后者不报错却全错？</li>
    <li>多头把参数量变成几倍？</li>
  </ol>
</div>

## 继续阅读 {#_9}

没有位置编码、也没有依赖顺序的 mask 时，self-attention 对 token 置换是**等变**的：输入换序，输出跟着换序，并不是输出完全不变。Causal mask 本身已经区分了前后；位置编码还能提供更直接的位置信号。接着看[残差连接](residual-connections.md)和[归一化](normalization.md)如何帮助训练，再回到[原版 Transformer](vanilla-transformer.md) 把整块拼起来。

本章公式的起点是 [Attention Is All You Need §3.2](https://arxiv.org/abs/1706.03762)；实现中的分块显存优化见 [FlashAttention](https://arxiv.org/abs/2205.14135)。

## 快速学习：Multi-Head Attention 的一句话与边界条件 {#multi-head-attention}

<details class="interview" markdown="1">
<summary>匹配、归一化、聚合，以及为什么要多头</summary>

**快速记忆**：Q/K 决定“从哪些位置读”，V 提供“读到的内容”。每个 head 用自己的投影来学习不同关系；多头不是简单地把总维度变大。

**参考回答**

> 每个 query 与所有 keys 做缩放点积，mask 后逐行 softmax 得到权重，再加权汇总 values。Q/K 的最后一维必须相同才能点积，V 的维度只决定输出宽度。多个 heads 在固定计算预算下并行学习不同关系，拼接后由 $W_O$ 混合。

<details markdown="1">
<summary><b>深挖</b>：如果 Q=K，会发生什么？</summary>

Softmax 之前的 Gram matrix $QQ^\top$ 是对称且半正定的，但逐行 softmax 的分母不同，所以最终 attention matrix 一般不对称。若进一步强制 $W_Q=W_K$，模型失去一部分有方向的匹配自由度；分开的投影允许“谁查询谁”与反方向拥有不同分数。

</details>
</details>
