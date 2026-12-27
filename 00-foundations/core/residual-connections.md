# 残差连接

**中文** · [English](residual-connections.en.md)

> 阅读时间：约 10 分钟 · 最近审阅：2026-10

老上海的早饭讲究“四大金刚”：大饼、油条、粢饭、豆浆。弄堂口的早点摊上，大饼 2 块，豆浆 3 块。这个礼拜，摊头爷叔在价目板边上贴了张调价单：大饼 +0.1，豆浆 −0.2，就是大饼贵一角，豆浆便宜两角。**现在各卖几钿（多少钱）？**

![弄堂口早点摊的价目板：大饼 2 元、豆浆 3 元，旁边贴着调价单：大饼 +0.1，豆浆 −0.2](../assets/scene-price-change.svg)

把调价单加到价目板上：大饼 2.1 块，豆浆 2.8 块。调价单只写**改了多少**，老价钿（原来的价格）还留在板上；哪个礼拜价钿不动，就不用贴，或者贴一张全是 0 的单子。

残差连接（residual connection）传数也是这样。输入是 `[2, 3]`，子层算出 `[0.1, -0.2]`，下一层收到的是 `[2.1, 2.8]`：第一个分量加 0.1，第二个减 0.2。子层给出的是**改动量**。如果这次不用改，输出两个零就行。

<span id="_1"></span>

## 残差路径提供恒等映射 {#_2}

<!-- path:step -->

把原输入记作 $x$，子层给出的改动量记作 $f(x)$。直接把 $f(x)$ 交给下一层，就丢掉了原来那条路；残差连接把它保留下来：

$$y = x + f(x)$$

如果 $f$ 为 0，这层就是恒等映射。多加一层时，不必重新学一遍怎样复制输入，只需学习需要修改的部分。但分支 $f$ 不会因为“不确定”就自动输出 0；初始化和训练仍会影响它实际学到什么。

> 这个类比只管“加上改动”这一件事。调价单是爷叔看了批发价写的，子层的改动却是从它要改的这组数里算出来的。训练时，这条直连的路还会把梯度传回来，下一节就讲这个。

## 梯度为什么能穿过去 {#_3}

<!-- path:step -->

反过来看。假设只有一个数，损失对输出的梯度是 1。沿直通的路传回 1，沿分支传回多少，取决于分支在这里的斜率 $f'(x)$。

<!-- widget:sketch-skip -->

<!-- path:result -->

如果斜率是 $-0.2$，传到输入的梯度就是 $1-0.2=0.8$。

这里用的是**导数**，和开头向量里恰好也是 $-0.2$ 的改动量没有关系。换回向量，直通的 1 变成单位矩阵 $I$，分支的斜率变成雅可比矩阵（Jacobian）：

$$\frac{\partial y}{\partial x} = I + \frac{\partial f}{\partial x}$$

上游梯度经过 $I$ 原样传回，再加上经过分支的那一份。两份仍有可能抵消。

如果每过一层，某个方向的梯度都缩小一点，回到最初几层时还剩多少？把 $L$ 层的导数连乘起来：

$$\frac{\partial y_L}{\partial x_0} = \prod_{l=1}^{L}\left(I + \frac{\partial f_l}{\partial x_{l-1}}\right)$$

这里的乘积按链式法则从最后一层往前排列，矩阵不能任意换序。展开后有一项是 $I\cdots I=I$，但**总梯度是所有项相加，不是只取这条通路**。[Identity Mappings](https://arxiv.org/abs/1603.05027)讨论了恒等路径为什么有利于传播。

没有残差时是纯连乘 $\prod_l J_{f_l}$。在一维例子里，每层导数为 0.8，40 层后就是 $0.8^{40}\approx0.000133$；高维还要看方向、奇异值和激活状态，不能简单地说整个矩阵“大于 1”或“小于 1”。

残差也有反例：若 $f(x)=-x$，则 $y=0$，导数是 $1-1=0$；若 $f(x)=x$，40 层的导数会是 $2^{40}$。因此残差让优化有更好的结构，却没有保证梯度永不消失或爆炸。

## 没有残差时梯度如何变化 {#_4}

<!-- path:step -->

用 40 层、宽度 64 的 tanh MLP 做一个小检查。权重标准差设为 $0.8/\sqrt{64}$，两组使用同一随机种子、权重和输入，只改变残差相加。目标取末层激活的平均值，因此两组末层收到相同的上游梯度：

![有无残差时梯度随深度的变化](../assets/residual-gradient.svg)

图里画的是每层激活的梯度范数，不是参数更新量。在这个设置下，普通堆叠往前传播时明显衰减，残差版本保留了较大的梯度。曲线不是一条水平线，也不表示梯度越大越好。

这里没有优化器更新，只做一次前向和反向。它检验的是这个输入、初始化和目标下的传播，不是训练收敛或泛化实验，也不能据此认定某个 gain 是所有 tanh 网络的“临界值”。

数字来自 [`../code/make_norm_figures.py`](../code/make_norm_figures.py)，改参数重跑图会跟着变。

## 常见误解 {#_5}

<!-- path:optional -->

**「残差主要是为了防止过拟合」** —— 这不是最初的出发点。[ResNet](https://arxiv.org/abs/1512.03385)关注的现象是普通网络变深后，连训练误差都可能更高。它首先改善优化；是否改善泛化仍要看验证数据，二者并不互斥。

**「加了残差就可以无限加深」** —— 不能。梯度仍可能不稳定，计算量、显存、数据和深度收益也都有限制。

**「$x + f(x)$ 里维度不一样怎么办」** —— 相加位置的 shape 必须兼容。可以用投影匹配 skip 分支；常见等宽 Transformer block 已保持 $d_\text{model}$，但换宽度或层级结构时仍要重新核对。

<details markdown="1">
<summary><b>进阶</b>：残差网络更像一个浅网络的集成</summary>

[Residual Networks Behave Like Ensembles](https://arxiv.org/abs/1605.06431)用长短不同的路径解释残差网络，并在论文设置里研究移除部分层的影响。这是理解传播的一种视角，不是说任意残差网络都能随意删层。

对于固定前向点的 Jacobian，$\prod_l(I+J_l)$ 可以展开成 $2^L$ 个矩阵乘积项。非线性前向函数本身却不能一般地拆成 $2^L$ 个彼此独立的网络输出，因为后层的输入已经依赖前层结果。

因此实际计算仍要依次经过各层，不能把这个解释当作“深度已经变成并行宽度”。

</details>

## 完整的子层还有一个 Dropout {#dropout}

<!-- path:optional -->

前面为了把残差讲透，式子是简化过的。2017 原版的子层实际长这样：

$$\text{LayerNorm}\big(x + \text{Dropout}(f(x))\big)$$

标准 inverted dropout 在训练时按概率 $p$ 置零，留下的激活除以 $1-p$，保持这一层输出的条件期望；eval 时关闭。它是一种正则化手段，不保证每个任务都获益。2017 Transformer 的 residual dropout 放在子层输出上，再与输入相加。

**若想保留恒等 skip，就把这里的 dropout 放在分支 $f(x)$ 上，而不是直接丢弃 skip 的元素。**

$$\underbrace{x + \text{Dropout}(f(x))}_{\text{恒等通路完好}} \qquad\text{vs}\qquad \underbrace{\text{Dropout}(x) + f(x)}_{\text{通路被打断}}$$

Dropout 放到 $x$ 上时，直接通路的 Jacobian 从 $I$ 变成随机对角矩阵。这是另一种结构，不再满足前面的恒等路径推导；但不能仅凭这一点宣称它完全无法训练。

是否使用 dropout、放在哪一层、概率多大，都要以具体模型配置和验证结果为准。不要把某个大模型的零 dropout 配置当作所有预训练或微调任务的通用答案。

## 和归一化怎么配合 {#_6}

<!-- path:step -->

残差、dropout 和归一化解决的是不同问题，但三者的**相对位置**会改变梯度路径：

$$\underbrace{\text{Norm}(x + \text{Dropout}(f(x)))}_{\text{post-norm，2017 原版}} \qquad\text{vs}\qquad \underbrace{x + \text{Dropout}(f(\text{Norm}(x)))}_{\text{pre-norm，分支内归一化}}$$

用开头的数字试一下。关掉 dropout，取一个能给出那组改动量的分支 $f(v)=0.1v-[0.1,0.5]$。LayerNorm 暂时忽略 $\epsilon$ 和仿射变换。

| 顺序 | 分支收到的输入 | 分支给出的改动量 | 这一层最后的输出 |
| --- | --- | --- | --- |
| Post-Norm | `[2, 3]` | `[0.1, -0.2]` | 把 `[2.1, 2.8]` 归一化，得 `[-1, 1]` |
| Pre-Norm | `[-1, 1]` | `[-0.2, -0.4]` | 加回原输入 `[2, 3]`，得 `[1.8, 2.6]` |

<!-- path:result -->

两行用的都是同一个 $f$。挪动归一化的位置，连分支算出的改动量也变了。

Post-norm 的梯度每层都要再乘一次 Norm 的 Jacobian，不再是纯恒等 skip。Jacobian 推导，以及 [On Layer Normalization](https://arxiv.org/abs/2002.04745) 对 warmup 的结论适用到哪里，放在[归一化](normalization.md#_3)的第 3 问。

pre-norm 把 norm 挪进分支里，保留恒等通路。各层更新仍会不断加到残差上，但尺度是否增大，还取决于更新之间的相关性和初始化。有些新架构不再让每层平等地累加：[Attention Residuals](../deep-dives/attention-residuals.md) 让每层按权重组合前面各层的输出，[DeepSeek-V4 的 mHC](../model-families/deepseek-v4.md) 把残差拆成多条流并约束混合矩阵。常见实现会在末尾加一个 final norm，控制送入输出头的尺度；它不负责解决所有中间层的问题。

![post-norm 与 pre-norm 的残差通路](../assets/transformer-block.svg)

## 常见问题 {#_7}

<!-- path:optional -->

<details class="interview" markdown="1">
<summary>残差连接解决了什么问题？</summary>

它让深层网络更容易学习相对输入的修正，并给 Jacobian 加上恒等项。总梯度仍可能发生抵消或放大，不能把一条通路的存在说成无条件稳定。

区分优化和过拟合时，先看训练误差，再看验证误差。训练误差变高，不能仅用“模型更大所以过拟合”解释。

</details>

<details class="interview" markdown="1">
<summary>为什么是相加不是拼接？ <span class="qa-given">题设：输入和残差分支的输出都是 $n\times d$，$n$ 是序列长度，$d$ 是特征维度。若沿特征轴拼接，下一层要接收多宽的输入？</span></summary>

相加之后还是 $n\times d$，沿特征轴拼接则变成 $n\times 2d$。如果下一层要投影回宽度 $d$，不计偏置，前者要 $d^2$ 个权重，后者要 $2d^2$ 个。

拼接（如 DenseNet）也能保留信息，但要为后续层增加的宽度安排参数和显存。相加保持当前宽度，便于堆叠；它不意味着能无限加深，也不要求各层参数量完全相同。

另外相加让「什么都不做」成为一个**可达的解**（$f=0$ 即恒等），拼接则需要后续层专门学出「忽略新拼进来的部分」。

</details>

<details class="interview" markdown="1">
<summary>残差相加后，$x+f(x)$ 的方差会怎样变化？ <span class="qa-given">题设：只看一个坐标。先假设两项不相关、方差都是 1，再考虑它们正相关的情况。</span></summary>

先对一个坐标写完整：

$$\operatorname{Var}(x+f)=\operatorname{Var}(x)+\operatorname{Var}(f)+2\operatorname{Cov}(x,f).$$

题设里，前两项各为 1。如果两项不相关，结果就是 2；如果相关系数为 $\rho>0$，结果变成 $2+2\rho$。

只有协方差可忽略、各层更新方差相近时，才近似随深度线性增长。若 $f=-x$，输出方差反而为 0。分支缩放可以控制每层增量；final norm 只控制末端送入输出头的尺度，不能把中间传播问题都修好。

检查实际激活和梯度分布，再决定初始化、残差缩放或归一化方案。

</details>

<details class="interview" markdown="1">
<summary>Pre-Norm 和 Post-Norm 怎么取舍？</summary>

Pre-norm 通常更容易优化深层网络，因为 Norm 位于分支而非主 skip 上；它仍需要合适的学习率、初始化和训练预算。

Post-norm 逐层归一化残差输出，训练条件和表示行为不同。质量结论要在可比预算下测，不能直接排出所有模型通用的优劣顺序。梯度路径的推导见[归一化](normalization.md#_3)。

</details>

<details class="interview" markdown="1">
<summary>Dropout 加在哪一步？为什么不能加在残差流上？</summary>

加在分支输出上：$x + \text{Dropout}(f(x))$。

若对 skip 的 $x$ 做 dropout，直接路径就变成随机掩码，不再是 $I$。这里解释的是为何标准残差分支这样放，不是证明任何其他 dropout 设计都无效。

另外，embedding dropout、attention dropout 和 residual dropout 不是同一个位置，核对配置时要分开。

</details>

<details class="interview" markdown="1">
<summary>残差和 LSTM 的 cell state 有什么关系？</summary>

两者都提供加法通路。LSTM 的 $c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$ 在固定门值时，沿 cell state 的直接导数是 forget gate；它接近 1 时有利于跨时间传播。总导数仍包含门对历史的依赖。

所以可以类比时间与深度上的传播，但不能说两种结构完全等价。

</details>

## 自检 {#_8}

<div class="taste-check">
  <strong>如果真的理解了，你应该能解释：</strong>
  <ol>
    <li>为什么说残差解决的是优化问题而不是过拟合？用什么实验现象能区分？</li>
    <li>$\partial y/\partial x = I + \partial f/\partial x$ 里的 $I$ 在反向传播时具体起了什么作用？ <span class="qa-given">题设：$x$ 和 $y$ 都是 $d$ 维列向量，损失是标量，上游梯度记作 $g$。</span></li>
    <li>post-norm 为什么会破坏这条通路？</li>
    <li>残差流的方差随深度怎么变？有哪些常见处理？ <span class="qa-given">题设：共 $L$ 层，初始方差为 1。先假设每个残差分支的输出方差为 1，且与输入不相关，再讨论这些假设不成立的情况。</span></li>
  </ol>
</div>

## 继续阅读 {#_9}

注意力、归一化、残差都齐了，可以拼成一整块——[原版 Transformer](vanilla-transformer.md)。

## 快速学习：Residual Connection 为什么让深度可训练 {#residual-connection}

<details class="interview" markdown="1">
<summary>Identity path、梯度与它没有解决的事</summary>

**快速记忆**：$y=x+f(x)$ 让 block 只需学习相对输入的增量，并给前向信息与反向梯度都保留一条恒等通路。

**参考回答**

> 残差连接（residual connection）的 Jacobian 是 $I+J_f$，保留了直接传播的项。$f(x)\approx0$ 时，整个块接近恒等映射；这是容易表示的解，不保证训练一定找到，也不保证加深后指标一定更好。

<details markdown="1">
<summary><b>深挖</b>：有 residual 就绝不会梯度消失吗？</summary>

不会。跨层 Jacobian 仍是 $\prod_\ell(I+J_{f_\ell})$，其谱仍可能失控；Post-LN 还会把 $J_{\mathrm{LN}}$ 放回主路径。Residual 提供有利结构，不是无条件稳定性证明，因此初始化、归一化、残差缩放和优化器仍然重要。

</details>
</details>
