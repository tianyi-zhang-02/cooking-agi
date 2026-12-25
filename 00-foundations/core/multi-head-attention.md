# 多头注意力（MHA）

**中文** · [English](multi-head-attention.en.md)

点单框里刚打完「两杯冰」。有人会接「拿铁」，也有人想点「美式」。要猜下一个词，模型能从前面读到什么？

## 读到「冰」，先把「拿铁」遮住 {#coffee-order}

<!-- path:step -->

沿用[分词那一篇](tokenization.md)的切法，训练时给模型整张小票 `两杯 | 冰 | 拿铁`。读到「冰」时，得先遮住「拿铁」。**两个注意力头（attention heads）看的是同样两个位置，却可以各有各的读法。**

<figure class="head-split">
  <div><b>头 A</b><span>两杯 75%</span><span>冰 25%</span></div>
  <div><b>头 B</b><span>两杯 25%</span><span>冰 75%</span></div>
  <figcaption>两行各分配 100%。被遮住的「拿铁」在两行里都分不到权重。</figcaption>
</figure>

还记得上篇查到的两行数吗？「两杯」是 `[1, 0]`，「冰」是 `[0, 1]`。先把每行变成一个数：第一项乘 2，第二项乘 4，再相加。这样「两杯」就得到 `1 × 2 + 0 × 4 = 2`，「冰」得到 `0 × 2 + 1 × 4 = 4`。这就是接下来要按比例混合的**值**（value）。

<!-- path:result -->

按图里的比例，头 A 算出 `0.75 × 2 + 0.25 × 4 = 2.5`。

<!-- path:turn -->

**换成头 B，结果更靠近 2 还是 4？**

<details markdown="1">
<summary>算完两个头，再看看 75% 到底指什么</summary>

头 B 算出 `0.25 × 2 + 0.75 × 4 = 3.5`，更靠近 4。把两个结果并排放好，得到 `[2.5, 3.5]`，下一层就能同时用到它们。

注意，我们算的是查表之后的向量，没拿词表编号 12 和 7 做加权平均。为了单看比例的影响，这里两个头用了同一套乘数。实际训练时，每个头都能学到自己的乘数，算出不同的值。

75% 只说某个头给了哪个位置多少权重。要知道「拿铁」的概率，还得用模型最后的输出给整个词表打分。

</details>

<!-- widget:coffee-receipt -->

如果能解释为什么「拿铁」分到的注意力是 0，却正是模型要猜的词，可以接着看[猜完以后怎么打分](../deep-dives/training-step.md)。想知道 75% 从哪儿来，下面把一个数换成一对数，逐步算出这些比例。

把「小猫 / 爱 / 睡觉」也当成三个 token。「爱」和小票上的「冰」一样，都在第二个位置。因果遮罩（causal mask）挡住了第三个位置。沿用刚才的比例：

<figure class="head-split">
  <div><b>头 A</b><span>小猫 75%</span><span>爱 25%</span></div>
  <div><b>头 B</b><span>小猫 25%</span><span>爱 75%</span></div>
  <figcaption>头 A 给「小猫」的权重是 75%，头 B 只给了 25%。两个头给「睡觉」的权重都是 0。</figcaption>
</figure>

<span id="_1"></span>

## 「爱」这一行怎么读？ {#_2}

<!-- path:step -->

先看头 A。假设「小猫」和「爱」的值向量（value vectors）分别是 `[2, 0]` 和 `[0, 4]`。按图里的比例加起来：

<!-- path:result -->

<p class="value-mix"><span>0.75 × [2, 0]</span> + <span>0.25 × [0, 4]</span> <span>= [1.5, 1]</span></p>

第一个数 1.5 全来自「小猫」，第二个数 1 全来自「爱」。为了看清权重的作用，我们让头 B 用同一对值向量。它把比例反过来，结果就成了 `[0.5, 3]`。

所以，75% 说的是头 A 在算这个向量时给了「小猫」多少权重。至于下一个词是不是「睡觉」，还得等后面的网络算完才知道。那 75% 是怎么来的？

## 从三个分数算到两个头的输出 {#attention-matrix}

<!-- path:step -->

刚才把每个词当作一个 token。现在把三个位置的输入向量排成三行，记作 $X$。在自注意力（self-attention）里，模型用三组学出来的投影矩阵，把同一个 $X$ 变成三张表：

$$
\begin{gathered}
Q=XW_Q\\
K=XW_K\\
V=XW_V
\end{gathered}
$$

我们取「爱」的**查询向量（query）**，跟三个位置的**键向量（key）**逐个做比较。比较结果决定各占多少，真正按比例加起来的，是最后一列的**值向量（value）**。

头 A 的查询向量取 $q_2=(\sqrt 2,0)$。下标 2 表示「爱」在第二个位置。表里的数都是为方便手算挑的。比如 $\ln 3$，等会儿取指数就还原成 3 了。

<div class="compact-table" markdown="1">

| $j$ | $k_j$ | $v_j$ |
| --- | --- | --- |
| 1 · 小猫 | $(\ln 3,0)$ | `[2, 0]` |
| 2 · 爱 | $(0,\ln 3)$ | `[0, 4]` |
| 3 · 睡觉 | $(\ln 4,\ln 4)$ | `[4, 4]` |

</div>

<details markdown="1">
<summary>这三张表多大？换成交叉注意力呢？</summary>

$Q,K,V$ 各是一张表，不是三个维度。序列有 $T$ 个位置时，每个头的 $Q,K$ 形状都是 $(T,d_k)$，这样两行才能做点积。$V$ 是 $(T,d_v)$，本例恰好 $d_v=d_k=2$，一般不要求相等。

交叉注意力（cross-attention）可以从另一条序列取 K/V。这时每个 query 仍然有一行分数，列数却由另一条序列的长度决定。见[原版 Transformer](vanilla-transformer.md)。

</details>

### 1. 从「爱」出发，给三个词打分 {#1-token}

$q_2$ 的第二个分量是 0，所以在这个例子里，点积只用到了每个 key 的第一个数。再除以 $\sqrt{d_k}=\sqrt 2$，三个分数就出来了：

$$
\begin{aligned}
s_{21}&=(\sqrt 2\cdot\ln 3+0)/\sqrt 2=\ln 3,\\
s_{22}&=(0+0)/\sqrt 2=0,\\
s_{23}&=(\sqrt 2\cdot\ln 4+0)/\sqrt 2=\ln 4.
\end{aligned}
$$

把另外两个位置也这样算一遍，就是一张 $3\times3$ 的分数表。用矩阵乘法可以一次算完：

$$
S=\frac{QK^\top}{\sqrt{d_k}},\qquad
S_{ij}=\frac{\mathbf q_i^\top\mathbf k_j}{\sqrt{d_k}}
$$

$S$ 是 $T\times T$ 的分数矩阵（attention scores）。行号 $i$ 表示谁在读，列号 $j$ 表示读谁。比如 $s_{23}$ 是「爱」给「睡觉」打的分。它偏偏还是这一行的最高分。此时 $V$ 一次都没用上。

### 2. 最高分给了答案，怎么办？ {#2-decoder-only}

在第二行，我们只允许模型读到「小猫」和「爱」。把第三个分数换成 $-\infty$，这一行就从 $(\ln 3,0,\ln 4)$ 变成了 $(\ln 3,0,-\infty)$。

对 GPT 这类自回归模型，每个位置 $i$ 都能看自己和左边的**所有**位置。把这条规则写成一个加到分数上的因果遮罩（causal mask）：

$$
M_{ij}=
\begin{cases}
0, & j\le i\\
-\infty, & j>i
\end{cases}
$$

把下面这张表横着读。第一行只看「小猫」，第二行多看一个「爱」，到第三行才看得见「睡觉」：

$$
S+M=
\begin{bmatrix}
s_{11} & -\infty & -\infty\\
s_{21} & s_{22} & -\infty\\
s_{31} & s_{32} & s_{33}
\end{bmatrix}
$$

这样，训练时三行可以一起算，第二行又读不到要预测的词。双向编码器通常允许读右边的词，但仍可能需要遮住补齐长度的空位（padding mask）。

### 3. 为什么恰好是 75% 和 25%？ {#3-softmax}

先把第二行的每个数取指数，再除以这一行的总和：

$$
\begin{aligned}
(e^{\ln 3},e^0,e^{-\infty})&=(3,1,0),\\
A_{2,:}&=\frac{(3,1,0)}{3+1+0}\\
&=(0.75,0.25,0).
\end{aligned}
$$

「小猫」占四份里的三份，「爱」占一份。「睡觉」虽然原来分数最高，遮住后连分母都不影响。**如果只是把第三个分数改成 0 呢？** 因为 $e^0=1$，它还是会分走五分之一。

每一行都独立做这件事，得到的才是注意力权重矩阵（attention weights）：

$$
\begin{gathered}
A=\operatorname{softmax}_{j}(S+M)
\end{gathered}
$$

这里的 $j$ 表示沿着列的方向归一化。固定一行 $i$，就有：

$$
\sum_j A_{ij}=1
$$

前提是这行至少有一个可见位置，且可见位置的分数有限。整行都被遮住时，分母也是 0，普通 softmax 没有定义，不能假定它会返回一行 0。

### 4. 把权重乘回去 {#4-value}

现在再看表格的最后一列。「小猫」贡献 `[1.5, 0]`，「爱」贡献 `[0, 1]`，「睡觉」贡献 `[0, 0]`。加起来正好是开头算出的 `[1.5, 1]`。把每一行都这样算，写成矩阵乘法就是：

$$
O=AV,\qquad
\mathbf o_i=\sum_j A_{ij}\mathbf v_j
$$

$A$ 的每一格只有一个数。它乘的是一整条向量，所以输出的每一行都有 $d_v$ 个数。这里正好是两个。

<!-- widget:sketch-row -->

再试试图里的「不遮住」。头 A 现在按 $3:1:4$ 分配权重，光是「睡觉」就贡献了 $0.5\times[4,4]=[2,2]$。加上前两个位置，输出变成 `[2.75, 2.5]`。模型还没猜，答案就已经混进了它拿来做预测的向量里。

**两个「周四」写得一模一样，能不能互换？** 把刚才的加权平均用到报名助手上。下面按 1 开始编号，每格暂算一个 token。前六格是提示词，后三格是训练时给的标准答案。

`通知 / 周四 / 18 / 点 / 问题 / 答：` → `周四 / 18 / 点`

第 6 格「答：」正在预测第 7 格。取一个头，第 2 格的分数是 $\ln 3$，其余可见分数都是 0。前六格的权重就是 $(1,3,1,1,1,1)/8$。现在固定 Q 和 K，只把某个位置的 V 向量中的一个分量加 8。

<!-- widget:event-case -->

只改第 2 格，这个头的输出就多了 $8\times 3/8=3$。只改第 7 格，输出一点都不变。因为在投影回模型宽度之前，这个分量的变化量就是

$$
\Delta h_6=\sum_{j=1}^{9} A_{6j}\,\Delta v_j.
$$

这也给了我们一个检查因果掩码（causal mask）的办法：把第 7 格的值改得很大，第 6 格仍应纹丝不动。若把后三格的分数填成 0 而非负无穷，第 7 格就会分到 $1/11$，答案偷偷参与了预测。

### 5. 换一个头，再把结果拼起来 {#5}

头 B 在「爱」这里用 $q_2=(0,\sqrt 2)$。这次只看 key 的第二个数。为了看清这个变化，我们特意让两个头算出的 K 和 V 数值相同；标准多头注意力（MHA）里，每个头都有自己的 Q、K、V 投影。

<div class="compact-table" markdown="1">

| 第 2 行 | 头 A | 头 B |
| --- | --- | --- |
| 取指数后 | `[3, 1, 0]` | `[1, 3, 0]` |
| 前两项权重 | 75%、25% | 25%、75% |
| 加权结果 | `[1.5, 1]` | `[0.5, 3]` |

</div>

**头内加权求和，头与头之间拼接。** 在「爱」这个位置，把两个结果拼成 `[1.5, 1, 0.5, 3]`，再乘输出投影矩阵 $W_O$，就能组合不同头的特征。比如把 $W_O$ 设为单位矩阵，输出就还是这四个数。

再对一下代码里的形状。每个位置有 4 个数，算上批次，每组投影的形状是 `[1, 3, 4]`。拆成两个头，再把头这一维移到位置前面，就得到 `[1, 2, 3, 2]`。前一个 2 是头数，后一个 2 是每头的维度。每个头都算一张 3 × 3 的权重表，合起来就是 `[1, 2, 3, 3]`。

<details markdown="1">
<summary>换成 4 个 token、8 维输入，哪几个数字会变？</summary>

拿 1 条有 4 个 token 的输入试一下：模型宽度取 8，拆成 2 个头，每头 4 维。每组投影从 `[1, 4, 8]` 拆头并交换轴，得到 `[1, 2, 4, 4]`（批次、头、位置、特征）。每个头算一张 4 × 4 的权重表，是因为有 4 个位置，不是因为每头恰好有 4 个特征。把输入换成 3 个 token，权重表就变成 3 × 3，每头输出仍是 4 维；拼回去，每个位置还是 8 维。

</details>

回头看这一行，三个字母就能对上刚才的三步：$S$ 是分数，$A$ 是比例，$O$ 是每个头按比例取回的向量。

$$
\begin{gathered}
S=QK^\top/\sqrt{d_k},\\
A=\operatorname{softmax}_{\rm row}(S+M),\\
O=AV.
\end{gathered}
$$

还可以反过来验算。头 A 如果连「爱」自己也不能读，权重就只剩 `[1, 0, 0]`，输出一定是「小猫」的 `[2, 0]`。后面讲[带缓存的解码](#cached-causal-mask)时，会遇到一个恰好算出这个错误结果的例子。

> 注意力里的 softmax 引入了非线性，决定不同位置怎样交换信息。前馈网络（FFN）的激活函数则在每个位置内部对特征做非线性变换。

想自己实现，可以从[一行分数](#1-token)跟到[合并两个头](#5)，再[用库函数核对](#_6)。如果你关心的是缓存大小，可以先看 [MHA、GQA 和 MQA 的对比](#compare-heads)。

## 一个头能算出任意向量吗？ {#_3}

<!-- path:step -->

先把一个头的三步合成常见的公式。这里暂时不加遮罩，相当于所有位置都可见：

$$
\begin{gathered}
\text{Attention}(Q,K,V)\\
= \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\end{gathered}
$$

要保留遮罩，就把它加回到取指数之前。单看第 $i$ 行，$\alpha_{ij}$ 就是刚才的 $A_{ij}$：

$$
\begin{gathered}
s_{ij}=\mathbf q_i^\top\mathbf k_j/\sqrt{d_k},\\
\alpha_{ij}=\frac{\exp(s_{ij}+M_{ij})}
{\sum_{\ell=1}^{T}\exp(s_{i\ell}+M_{i\ell})},\\
\mathbf o_i=\sum_j\alpha_{ij}\mathbf v_j.
\end{gathered}
$$

我们能不能只改权重，让第二行的输出变成 `[2, 4]`？不行。只要「睡觉」仍被遮住，分给「小猫」的比例是 $p$，留给「爱」的就只有 $1-p$。结果只能是 $(2p,4(1-p))$。要拿到第一个数 2，就得把全部权重给「小猫」，第二个数也就成了 0。

画在平面上，`[1.5, 1]` 和 `[0.5, 3]` 都落在 `[2, 0]` 与 `[0, 4]` 之间的线段上。这就是**凸组合（convex combination）**：权重随输入变化，但始终非负、和为 1。这个结论说的是没有注意力 dropout 时、输出投影之前的单个头，不能直接套到经过投影和残差相加的整个 Transformer 层。

## 为什么除以 $\sqrt{d_k}$ {#sqrtd_k}

<!-- path:step -->

刚才头 A 给「小猫」分了 75%。如果点积后不除以 $\sqrt 2$，两个可见位置的分数差就从 $\ln 3$ 变成了 $\sqrt 2\ln 3$。「小猫」的权重会变成 $3^{\sqrt 2}/(3^{\sqrt 2}+1)$，约 **82.5%**。词没换，点积也没换，比例却更悬殊了。

每个头有 64 维时，这个差别可以很大。比如两个点积分别是 8 和 −8：

| 怎么处理分数 | 送进 softmax 的值 | 两个位置分到的权重 |
| --- | --- | --- |
| 不缩放 | `[8, −8]` | 约 `[0.9999999, 0.0000001]` |
| 除以 $\sqrt{64}=8$ | `[1, −1]` | 约 `[0.881, 0.119]` |
| 只减去最大值 | `[0, −16]` | 与第一行相同 |

不缩放时，第二个位置几乎不起作用。缩放是为了避免仅仅因为维度变大，softmax 就把权重都压到一个位置上。模型如果确实需要集中看一个词，依旧可以学出很大的分数差。

表里最后一行也很有用。**除以 8 改变了分数差，减去 8 没有。** 后者只是让取指数时不容易溢出。比如 `[1000, 1000]`，减去最大值就成了 `[0, 0]`，结果仍然是 `[0.5, 0.5]`。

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

写代码时，$d_k$ 取**每个头**里做点积的那一维。我们的模型宽度是 4，但每个头只拿两个数做点积，所以除以 $\sqrt 2$，不除以 $\sqrt 4$。遇到 QK 归一化（QK normalization）或可学习的温度参数，要看具体模型的公式；单靠缩放不能保证训练稳定。

### 反向传播时，另一个词的分数也有影响吗？ {#softmax-backward}

拿头 A 输出的第一个数当作一个简单的损失：$\ell=2\alpha_{21}=1.5$。「爱」的值向量是 `[0, 4]`，它对第一个数的直接贡献是 0。如果把「爱」的分数调高一点，损失会变吗？

会。两个位置用的是同一个分母。「爱」分得多了，「小猫」就分得少了，损失也会跟着下降。对遮罩前的分数求导：

$$
\begin{aligned}
\partial\ell/\partial s_{21}&=2(0.75)(1-0.75)=0.375,\\
\partial\ell/\partial s_{22}&=-2(0.75)(0.25)=-0.375.
\end{aligned}
$$

第三个位置被遮住了，改它的原始分数不会影响输出，梯度为 0。另一个方便手算的检查是让两个位置各分一半，损失只取第一个权重。此时梯度是 $(0.25,-0.25)$，漏算分母的影响就会误写成 $(0.25,0)$。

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

## 把一个头加宽，能代替两个头吗？ {#_4}

<!-- path:step -->

头 A 的两个分量都得按 75% 和 25% 混合。即使把它加宽到四维，后两个分量也得照这个比例来。换成两个头，前两维可以按 3:1 取，后两维可以按 1:3 取。

$$
\begin{gathered}
\text{head}_i=\\
\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V),\\
\operatorname{MultiHead}=\\
\operatorname{Concat}(\text{head}_1,\ldots,\text{head}_h)W^O.
\end{gathered}
$$

这里的 $\operatorname{Concat}$ 沿特征维拼接，$W^O$ 就是前面的 $W_O$。固定总宽度时，投影和两次矩阵乘法的总计算量相近。不过，如果实现里保留每个头的完整权重表，或者为不同的头分别启动计算内核（kernel），显存和调度开销仍然可能增加。

<div class="bilingual-note bilingual-intro">
  <span>逐概念双语 · CONCEPT-BY-CONCEPT</span>
  <p>点 <strong>English ↻</strong>，可以对照这一段的英文说法。</p>
</div>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 1. 512 个分量，为什么只有一套权重？ {#1}

把刚才的例子放大。令 $d_{\text{model}}=512$，先用一个头，暂时省略遮罩：

$$
\begin{gathered}
A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{512}}\right)\\
O=AV.
\end{gathered}
$$

在「爱」这个位置，$A$ 里只有一行权重。$V$ 有 512 列，每一列都要乘同一行。

再读一句长一点的：「小明把书送给小红，因为她很喜欢阅读。」读到「她」，想弄清她指谁，可能要回头看「小红」和谁收到了书。想弄清这半句跟前面是什么关系，紧挨着的「因为」也很重要。单头可以把指代、语法和语义角色都编码在向量里，只是没法给不同分量各选一套位置权重。

如果第 $i$ 个头有自己的投影，就可以单独算出一张权重表：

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

有了 $A_1,\ldots,A_h$，一组特征可以多取些「小红」的信息，另一组多看附近的词。这里只是举例。模型没有预先指定谁管指代、谁管语法，几个头也可能学得很像。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">1. What do all 512 features share?</div>

Suppose $d_{\text{model}}=512$. One full-width attention head computes

$$
\begin{gathered}
A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{512}}\right)\\
O=AV.
\end{gathered}
$$

At “love,” head A used the same 75/25 split for both coordinates. A 512-dimensional head still uses just one split for all 512 coordinates at that position.

Consider “Ming gave Hong a book because she loves reading.” At “she,” the model might use the name “Hong” to resolve the pronoun, the role of the recipient to interpret the sentence, and the nearby “because” for syntax. One head can encode several of these clues in its values, but it still has to mix the positions in the same proportions for every channel.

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

Heads can learn different matrices $A_1,\ldots,A_h$. Now one group of features can draw heavily on “Hong” while another draws on nearby words. These are possible patterns, not assigned jobs. Several heads can learn similar patterns.

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 2. 为什么是 8 个头，每头 64 维？ {#2}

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

所以在这个设定下，不计偏置，标准 MHA 的 Q、K、V 和输出投影加起来是 $4d_{\text{model}}^2$ 个参数。只改头数，不改总宽度，这个数就不变。

算起来也不用让 8 个头排队。以 Q 为例，一次大矩阵乘法就能得到全部 8 个头的结果，再拆维度（reshape）、交换轴（transpose），排成 `(B, H, T, d_head)`。下面的代码对 Q、K、V 各做一次这样的投影，所以光这一步就有三次矩阵乘法（GEMM）。

自注意力中三者使用同一输入 $X$，还可以拼接权重，把 QKV 投影融合成一次 GEMM：
$X[W_Q\;W_K\;W_V]=[XW_Q\;XW_K\;XW_V]$，再拆出 Q、K、V。输出投影 $W_O$
仍是单独的运算；是否融合 QKV 是实现选择，不是多头拆分本身保证的性质。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">2. Why eight heads of width 64?</div>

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

### 3. 头越多就越好吗？ {#3}

假如头 B 学到的投影跟头 A 完全一样，拼起来的就是两份 `[1.5, 1]`。多一个头，模型就多了一次单独打分、汇总信息的机会。它会不会用好这个机会，在没见过的数据上能不能表现得更好（泛化，generalization），得另做实验。

固定总宽度时，头越多，留给每个头的维度就越少。有些头做了重复的工作，在特定任务上剪掉也几乎不影响结果。增加头数也不排除过拟合的可能。

比如，读一段手机新闻时，发现某个头特别关注「苹果」，能说它专门负责公司名、另一个头专门负责水果吗？光看权重还不够。要检验它到底起了什么作用，可以替换这个头的激活值，看输出跟着怎么变。具体做法见[电路分析里的 IOI 实验](../../11-frontier/interpretability/circuits.md)。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">3. Do more heads always help?</div>

What if head B learned exactly the same projections as head A? We would concatenate two copies of `[1.5, 1]`. Having two heads gives us the option to learn different matching rules and different summaries. It doesn't guarantee that the model will use that capacity or generalize better.

At fixed width, each extra head leaves fewer dimensions per head. Some heads end up doing similar work and can be pruned with little loss on a particular task. The model can also overfit.

Suppose one head attends strongly to “Apple” in a story about a phone. That alone doesn't establish that it handles the company and another head handles the fruit. To test a claim about what a head does, change its activations and measure the effect. For an example, see [activation patching on the IOI task](../../11-frontier/interpretability/circuits.en.md).

</div>
</section>

## MHA、GQA、MQA：哪些头可以共用 K 和 V？ {#compare-heads}

<!-- path:optional -->

回到「小猫爱睡觉」。我们特意让两个头的 K 和 V 取了相同的数，头 A 和头 B 照样给出了不同的权重。既然如此，能不能直接让几个头共用一份 K 和 V，解码时就少存几份？

解码器已经读了 4 个 token，正要读第 5 个。这一层有 8 个查询头，每个键（key）和值（value）都是 64 维。如果几个头共用一对 K/V，第 5 个 token 能省下多少缓存？

<!-- widget:sketch-heads -->

<details class="plot-table" markdown="1">
<summary>对照三种做法的计算过程</summary>

| 做法 | 8 个 query 头怎样取 K/V？ | 每 token 新增的缓存元素 |
| --- | --- | ---: |
| MHA | 各用各的一对 K/V | 8 × 2 × 64 = 1,024 |
| 分组查询（GQA） | 每 4 个头共享一对，共 2 对 | 2 × 2 × 64 = 256 |
| 多查询（MQA） | 8 个头共用一对 | 1 × 2 × 64 = 128 |

</details>

这里数的是**单条序列、单层的元素**，不是字节，也不是整台机器的峰值显存。共享 K/V 不等于共享注意力权重：同一组里的两个 query 仍可能一个偏向第 1 个词，一个偏向第 4 个词。[GQA 原论文](https://aclanthology.org/2023.emnlp-main.298/)

再改另一个条件。如果第 5 个位置只许看最近 3 个（含自己），它就看第 3、4、5 个位置；这是**滑动窗口**，改的是能看多远。换成 [FlashAttention](https://arxiv.org/abs/2205.14135) 则是换一种分块计算方式，少读写显存，并不自动缩短窗口。这几种做法可以组合，不是从低级到高级的排名。想把参数拨一拨，看缓存数字怎样变，可以打开 [Transformer Lab](../transformer-lab.md#tx-kv-heads)；想看代码逐步从 MHA 变成 GQA、再到 MLA，读[同一个 attention 的五种写法](../../learn/ml-exercises/attention-ladder.md)。

## 从零实现时最容易错的六处 {#_5}

<!-- path:optional -->

如果手写的头 A 算出来跟图里不一样，可以先打印第二行。看「睡觉」的权重是不是 0，前两项加起来是不是 1，再回头查是哪一步出错了。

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

## 手写的结果和库函数对得上吗？ {#_6}

<!-- path:optional -->

把图里的数放进下面的 NumPy 函数，`q` 只传「爱」这一个位置，`k` 和 `v` 各传三个位置。因为只算这一行，遮罩也只需要一行。先核对它，再去查整层的拆头和合头。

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

用这段代码复算开头的图。`queries` 有两个头，每个头只查「爱」这一个位置。`keys` 和 `values` 都只写一份，靠广播（broadcasting）让两个头用上同一组数。这里 `True` 表示遮住，和后面的 SDPA 接口正好相反。

```python
queries = np.sqrt(2) * np.eye(2)[None, :, None, :]
keys = np.log([[3, 1], [1, 3], [4, 4]])[None, None, :, :]
values = np.array([[2., 0.], [0., 4.], [4., 4.]])[None, None, :, :]
blocked = np.array([False, False, True])
outputs, weights = attention(queries, keys, values, blocked)
np.testing.assert_allclose(weights[0, :, 0], [[.75, .25, 0], [.25, .75, 0]])
np.testing.assert_allclose(outputs[0, :, 0], [[1.5, 1], [.5, 3]])
unmasked, _ = attention(queries, keys, values)
np.testing.assert_allclose(unmasked[0, 0, 0], [2.75, 2.5])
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

<!-- path:optional -->

假设「小猫」已经存在缓存里，现在只输入「爱」。虽然只有一行 query，它仍然要读「小猫」和「爱」两个位置，所以头 A 还应该输出 `[1.5, 1]`。如果把这唯一的一行当成整句话的第一行，只允许它看第一个 key，就会误算成 `[2, 0]`。

再看一次追加两个 token 的情形。从这里开始按代码习惯从 0 编号。缓存里已有位置 0、1、2，新来的是位置 3、4。我们只算两个新 query，却要读五个 key。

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

<!-- path:optional -->

<details class="interview" markdown="1">
<summary>多头注意力有多少参数？ <span class="qa-given">题设：模型宽度为 $d$，有 $h$ 个头，每头宽 $d/h$。只算 Q、K、V 和输出投影的权重，不计偏置。</span></summary>

以 Q 为例，一个头的投影矩阵有 $d\times(d/h)$ 个权重，合起来是 $h\times d\times(d/h)=d^2$。K 和 V 各占 $d^2$，拼回宽度 $d$ 之后，输出投影再占 $d^2$。合计 **$4d^2$**，不含偏置。只要模型宽度不变，多分几个头并不会增加参数量。

</details>

<details class="interview" markdown="1">
<summary>时间和显存复杂度是多少？ <span class="qa-given">题设：每批 $B$ 条序列，每条长 $n$ 个 token。模型宽度为 $d$，有 $h$ 个头。计算整段自注意力的前向开销，包含投影。显存只算显式保存的注意力权重。</span></summary>

这里的 $n$ 就是上文的序列长度 $T$。四次投影都要处理 $Bn$ 个向量，共需 $O(Bnd^2)$。每个头要算 $n^2$ 对位置，每对做一次长度为 $d/h$ 的点积。乘上 $Bh$ 个头，再算权重与 V 的乘积，两步合计 $O(Bn^2d)$。所以总时间复杂度为 $O(Bnd^2+Bn^2d)$。

如果显式保存权重，每个头都要留一张 $n\times n$ 的表，共 $O(Bhn^2)$ 个元素。FlashAttention 分块计算，不用把整张表写回显存，但稠密注意力的计算量仍随序列长度平方增长。其他激活、KV 和参数也仍占显存。

</details>

<details class="interview" markdown="1">
<summary>Q 和 K 为什么用两个不同的矩阵，不能共享？ <span class="qa-given">题设：考虑同一段长 $n$ 的序列，Q、K 的形状都是 $n\times d_k$。不加位置变换或 mask。分别比较 softmax 前后的对称性。</span></summary>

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
<summary>mask 为什么要在 softmax 之前加？填 0 行不行？ <span class="qa-given">题设：一行分数为 $[-2,-1]$，第二个位置不可见。分别用负无穷和 0 替换第二个分数，比较第一个位置的权重。</span></summary>

用 $-\infty$ 时，只剩第一个位置，权重是 1。换成 0 后，第一个位置的权重只有 $e^{-2}/(e^{-2}+1)\approx0.119$。本来不该看的位置反而拿走了约 88% 的权重。

给禁止位置的 logit 加 0 不会屏蔽它；把 logit 设成 0 也仍有 $e^0=1$ 的未归一化权重。softmax 前设成 $-\infty$ 才把它从分母里去掉。softmax 后置零再重新归一化，在非空有效支持集上数学等价，但仅置零不等价，数值稳定性也更难处理。

</details>

## 自检 {#_8}

<div class="taste-check">
  <strong>合上公式，试试这四道题：</strong>
  <ol>
    <li>不看代码，写出缩放点积注意力，并用两个分数说明“先 mask”和“softmax 后只置零”的区别。 <span class="qa-given">题设：单头，Q、K 宽度为 $d_k$。两项缩放后的分数都是 0，第二项不可见，后置零时不再归一化。</span></li>
    <li>为什么除的是 $\sqrt{d_\text{head}}$ 而不是 $\sqrt{d_\text{model}}$？不除会怎样？ <span class="qa-given">题设：$d_\text{model}=d$，均分给 $h$ 个头，每头宽 $d_\text{head}$。假设 Q、K 各分量独立、均值为 0、方差为 1。</span></li>
    <li><code>view(B,T,H,dh).transpose(1,2)</code> 和 <code>view(B,H,T,dh)</code> 的结果差在哪？为什么后者不报错却全错？ <span class="qa-given">题设：连续存储的输入是两个 token 的向量 [0,1,2,3] 和 [4,5,6,7]。批大小 B=1，序列长 T=2，头数 H=2，每头宽 dh=2。</span></li>
    <li>多头把参数量变成几倍？ <span class="qa-given">题设：输入和输出宽度都固定为 $d$。从单头换成 $h$ 头，每头宽 $d/h$，两边都算四个投影，不算偏置。</span></li>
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
