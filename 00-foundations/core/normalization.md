# 归一化：BatchNorm、LayerNorm 与 RMSNorm

**中文** · [English](normalization.en.md)

> 阅读时间：约 17 分钟 · 最近审阅：2026-10

你和朋友都在记跑量。你第一天跑了 1 公里，第二天跑了 3 公里；朋友第一天休息，第二天跑了 7 公里。**你第一天的 1 公里，算多还是少？**

![跑量本：你和朋友两天的跑量，你第一天的 1 公里被圈了出来](../assets/scene-running-log.svg)

和自己第二天的 3 公里比，1 公里偏少；和朋友同一天的 0 公里比，反倒偏多。**归一化（normalization）之前，先圈出要一起算的那几个数。**

把跑量记成两行：你是 `[1, 3]`，朋友是 `[0, 7]`。每行一个人（样本），每列一天（特征）。盯住左上角的 1，试试横着算和竖着算。

<!-- widget:sketch-norm -->

先忽略防止除零的小量 $\epsilon$，也不加可学习的缩放和平移。横着看 `[1, 3]`，均值是 2，标准差是 1，LayerNorm 算出 `(1 − 2) / 1 = −1`，整行变成 `[-1, 1]`。竖着看 `[1, 0]`，均值和标准差都是 0.5，训练时的 BatchNorm 算出 `(1 − 0.5) / 0.5 = +1`。**换了比较对象，连正负号都变了。**

## 哪些数一起算？ {#_1}

<!-- path:step -->

所以，**一个数比均值大还是小，得先说清楚跟谁比。** 这张表里，BatchNorm 比的是不同样本的同一个特征：同一天，不同的人。LayerNorm 比的是一条样本里的不同特征：同一个人，不同的天。

> 跑量本里两列都用公里。模型里的特征未必有相同的含义，LayerNorm 仍会在指定的特征维度上一起算均值和方差。

RMSNorm 也横着看，但它不减均值。第一行的均方根（root mean square）是 $\sqrt{(1^2+3^2)/2}=\sqrt5$，所以第一个数变成 $1/\sqrt5\approx0.447$。下图把两行扩成一批样本，圈出的数一起参与计算。

![三种归一化各自沿哪条轴](../assets/norm-axes.svg)

换成形状为 `[B,T,d]` 的序列，每个 token 都有一行这样的特征。`LayerNorm(d)` 和 `RMSNorm(d)` 只在这一行里算；写成 `(T,d)` 就把不同位置也混在了一起。**想知道是否逐 token 归一化，要看 `normalized_shape`。** [LayerNorm](https://docs.pytorch.org/docs/2.14/generated/torch.nn.LayerNorm.html) 和 [RMSNorm](https://docs.pytorch.org/docs/2.14/generated/torch.nn.RMSNorm.html) 的接口都允许归一化多个末尾维度。

还有个问题：换一个朋友来比，你第一天的结果会跟着变吗？BatchNorm 在训练和推理时用的统计量可能不同。看完公式，我们就用同一批数试一次，再看变长序列、单样本和自回归生成。

## 三个公式 {#_2}

<!-- path:step -->

**BatchNorm**（对每个特征 $j$，在批次维上统计）：

$$\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}, \qquad \sigma_j^2 = \frac{1}{N}\sum_{i=1}^{N}(x_{ij}-\mu_j)^2$$

$$\hat{x}_{ij} = \frac{x_{ij}-\mu_j}{\sqrt{\sigma_j^2+\epsilon}}, \qquad y_{ij} = \gamma_j \hat x_{ij} + \beta_j$$

**LayerNorm**（对每个样本 $i$，在特征维上统计）：

$$\mu_i = \frac{1}{d}\sum_{j=1}^{d} x_{ij}, \qquad \sigma_i^2 = \frac{1}{d}\sum_{j=1}^{d}(x_{ij}-\mu_i)^2, \qquad y_{ij} = \gamma_j\,\frac{x_{ij}-\mu_i}{\sqrt{\sigma_i^2+\epsilon}} + \beta_j$$

**RMSNorm**（按均方根缩放，常见写法只保留可学习增益 $\gamma$）：

$$y_{ij} = \gamma_j\,\frac{x_{ij}}{\sqrt{\frac{1}{d}\sum_{k} x_{ik}^2+\epsilon}}$$

这些写法中的 $\gamma$，以及使用时的 $\beta$，都是**按特征维**学习的，长度为 $d$。BatchNorm 与 LayerNorm 要先分清统计轴；LayerNorm 与 RMSNorm 则沿同一特征轴，但分母分别来自方差和原始二阶矩。RMSNorm 不是“假设均值已经等于 0 的 LayerNorm”。

<!-- path:result -->

把开头的 `[1, 3]` 整体加 10，得到 `[11, 13]`。忽略 epsilon，LayerNorm 仍输出 `[-1, 1]`；RMSNorm 的分母从 $\sqrt{5}$ 变成 $\sqrt{145}$，输出当然也变了。它没有去掉这次平移。

至于 Norm 放在子层前还是后，那是 **Pre-Norm / Post-Norm 的另一个选择**，不能与使用哪种归一化公式混为一谈。[RMSNorm 原论文](https://arxiv.org/abs/1910.07467)讨论的正是去掉 re-centering 后的尺度归一化。

## 同一批数据，train 和 eval 为什么不一样？ {#train-eval-statistics}

<!-- path:step -->

上面的 BatchNorm 公式用二维输入举例；在 `[N,C,L]` 上，`BatchNorm1d` 对每个 channel 沿 `N,L` 统计。默认训练用当前输入的统计量，eval 用积累下来的 running statistics；`track_running_stats=False` 时 eval 也用当前输入。它们是统计状态，不是由优化器学习的 gamma / beta。[PyTorch 2.14 文档](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm1d.html)明确区分了这些行为（2026-10 核对）。

这次把 `1` 和 `3` **竖着放**：输入是 `[[1], [3]]`，两条样本、一个特征。前后两次输入完全一样，只把训练模式切成了评估模式，为什么结果变了？为方便手算，设 `eps=0`、关闭仿射变换（affine），并用 `momentum=1` 让这批数直接决定运行统计量（running statistics）。

<figure class="worked-update worked-update--pairs" id="normalization-train-eval" lang="zh-CN">
<figcaption>同样输入 [1, 3]，分母不同</figcaption>
<ol>
<li><span>训练前向</span><strong>[-1, 1]</strong><p>均值 2；平方偏差之和为 2，除以样本数 2，方差为 1。</p></li>
<li><span>随后切到 eval</span><strong>约 [-0.707, 0.707]</strong><p>存储的方差用了样本数减一作分母，得到 2；这次除的是 √2。</p></li>
</ol>
</figure>

这里有两个分母：训练前向用 $v_b=\sum(x-\mu)^2/m$；更新 running variance 用 $v_u=\sum(x-\mu)^2/(m-1)$。$m$ 是每个 channel 参与统计的值数。若 `momentum=a`，更新为 $v_{\rm run}\leftarrow(1-a)v_{\rm run}+av_u$，均值也按同样的加权方式更新。这不是优化器的 momentum。[原始 BN 论文 §3.1](https://proceedings.mlr.press/v37/ioffe15.pdf)也区分了训练统计量与推理时的估计量。

<details markdown="1">
<summary>用几行代码复算（PyTorch 2.8 / CPU）</summary>

```python
import torch

def batchnorm_train_eval_example():
    inputs = torch.tensor([[1.0], [3.0]])
    norm = torch.nn.BatchNorm1d(1, eps=0, momentum=1, affine=False)
    training = norm(inputs)
    stored_variance = norm.running_var.clone()
    norm.eval()
    evaluation = norm(inputs)
    return training, evaluation, stored_variance

training, evaluation, stored_variance = batchnorm_train_eval_example()
print(training.flatten().tolist())
print(evaluation.flatten().tolist(), stored_variance.item())
```

默认 `momentum=0.1` 时还会混入之前的统计量，上面的数字就不适用了。这个例子故意选 `momentum=1`，只是为了单独看清方差估计的区别。代码在 PyTorch 2.8 / CPU 上运行过；2026-10 对照 2.14 文档，BatchNorm 的这些行为没有变。

</details>

### 梯度累积，并没有把 BN 的 batch 变大 {#batchnorm-accumulation}

BatchNorm 在每次前向传播时就用当前这批样本算好了均值和方差。梯度累积推迟的是参数更新，不能让第一批样本在归一化时看到第二批。

训练时，把 `[0,2,10,12]` 一次送进 BatchNorm，均值是 6；拆成 `[0,2]` 和 `[10,12]` 两批，均值分别是 1 和 11。**梯度累积不能把这两次归一化合成一次。** BN 的 running statistics 也是每次前向更新，不是等到 `optimizer.step()` 才更新。

从 running mean 为 0、running variance 为 1 开始，用 `momentum=0.1`：

| 喂数据的方式 | 最后 running mean | 最后 running variance |
| --- | ---: | ---: |
| 4 个值一起前向 | 0.6 | 4.3667 |
| 分两次、每次 2 个值 | 1.19 | 1.19 |

第一行的样本方差是 $104/3$；第二行每批都是 2，但更新了两次。输入的归一化结果、后续 loss 和梯度也可能不同。因此不能把“有效 batch size 一样”当成带 BN 训练等价的证明。

还有一个常见混淆：`torch.no_grad()` 关闭梯度记录，不会切换 BN 模式；训练模式下仍会更新 running statistics。要用已有统计量做验证，通常是 `.eval()` 加 `no_grad()`，分别控制两件事。[Autograd 文档](https://docs.pytorch.org/docs/2.14/notes/autograd.html#evaluation-mode-nn-module-eval)

## 归一化放在哪里，为什么？ {#_3}

<!-- path:step -->

需要先补输入特征的 min–max 与 Z-score，可以看[预处理和网络 Norm 的区别](../deep-dives/generalization.md)。

<details class="interview" markdown="1">
<summary>1. 为什么深层网络需要 normalization？</summary>

**快速学习**

残差网络不断做

$$
x_{\ell+1}=x_\ell+f_\ell(x_\ell).
$$

如果每层分支输出的尺度都没有约束，残差相加会让不同深度的激活尺度逐渐漂移；反向传播时，不同方向的曲率和梯度尺度也可能相差很大。结果未必是单调爆炸，更常见的麻烦是**同一个学习率很难同时适合所有层和所有方向**。

Normalization 给每个 sublayer 一个尺度更可预测的输入，降低训练对初始化和参数尺度的敏感度，通常改善有效条件数（effective conditioning），因此更容易使用较大的学习率并训练更深的网络。

**参考回答**

> 残差流会持续累积各层更新；若 sublayer 输入尺度不断漂移，激活和梯度的数值范围会越来越难控制，优化问题也会变得病态。LayerNorm / RMSNorm 把每个 token 送入子层前的尺度拉回稳定范围，改善梯度传播和优化条件，因此深层 Transformer 更容易训练。

<details markdown="1">
<summary><b>深挖</b>：残差尺度、condition number 与“稳定”到底指什么？</summary>

如果暂时假设各层残差更新近似不相关，

$$
\operatorname{Var}(x_L)
\approx
\operatorname{Var}(x_0)+
\sum_{\ell=0}^{L-1}\operatorname{Var}\big(f_\ell(x_\ell)\big).
$$

这解释了为什么残差流的尺度可能随深度增长。但真实网络里各项相关、权重也会适应，所以它不是“方差必然线性增长”的定理。更准确的说法是：**深度可能带来尺度漂移（scale drift），Norm 则控制送入每个分支的输入尺度。**

从优化角度看，如果 Hessian 在不同方向的特征值跨度很大，同一个学习率可能在高曲率方向引起发散，在低曲率方向又走得太慢。归一化不能保证全局 Hessian 的条件数一定良好，但它减少了层间尺度差异，通常能让梯度随参数扰动的变化更平滑，改善有效条件数（effective conditioning）。

还要注意：Pre-LN 并没有让残差流 $x_\ell$ 自身始终保持单位方差；它只是先把 $\operatorname{Norm}(x_\ell)$ 送进 Attn / FFN。常见配方会在末尾加入 final LN，控制交给输出头的尺度，例如 [Xiong 等论文表 1](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf) 的 Pre-LN 结构。这是具体架构的选择，不能仅由“分支前做 Norm”推出末尾在数学上必须有 LN；复现已有模型时仍应保留其配置要求的 final norm。

</details>

</details>

<details class="interview" markdown="1">
<summary>2. 为什么 Transformer 通常不用 BatchNorm？</summary>

**快速学习**

1. **变长序列与填充（padding）**：普通 `BatchNorm1d` 不接收 padding mask，填充值会混入统计。若自己汇总有效 token 来计算统计量（pooled statistics），长度 `[3,1]` 会贡献 4 个 token；只有“每个位置单独统计”的实现，才会在后部位置只剩一个有效样本。
2. **依赖批次组成（batch composition）**：训练时换一组同批样本，同一个 token 的输出也会改变；小 batch 的统计量尤其容易受噪声影响。
3. **训练与推理不一致（train / inference mismatch）**：训练用当前批次的统计量，推理通常改用运行统计量（running statistics）。自回归解码常是小 batch 或 batch size 1，不能依赖当前批次提供可靠的统计量。
4. **可能破坏因果性（causality）**：若用当前序列计算统计量，并把时间轴也算进去，未来 token 会影响过去 token，绕过因果注意力掩码。使用冻结的 running statistics 没有这条旁路。

Transformer 常用的 `LayerNorm(d)` 只统计每个 token 的 hidden features，不依赖 batch、其他位置或 train/eval 模式。`LayerNorm((T,d))` 则不是这个行为：修改最后一个 token，也会影响第一个 token 的输出。

**参考回答**

> Transformer 通常沿每个 token 的 hidden dimension 使用 LN，训练与推理的归一化方式相同。BN 还要处理 batch composition、padding 和 running statistics；如果从当前序列跨 time 统计，就会读到未来位置。关键是统计轴和模式，而不只是层的名字。

<details markdown="1">
<summary><b>深挖</b>：BatchNorm 什么时候真的会泄漏未来？</summary>

必须看张量布局和 reduction axes，不能笼统说“BN 一定泄漏”。

- 若对 $X\in\mathbb R^{B\times T\times d}$ 的每个位置 $t$，只沿 $B$ 统计，那么当前位置不会直接读取同一序列的未来 token；但输出仍依赖同 batch 的其他样本；有 padding 时，每个位置的有效样本数还可能不同。
- 若像常见的 sequence <code>BatchNorm1d</code> 训练前向那样，从当前输入同时沿 $B$ 和 $T$ 统计，那么 $\mu_j,\sigma_j$ 包含 $t'>t$ 的 token。此时位置 $t$ 的归一化结果已经带有未来信息，causal mask 只限制 attention，挡不住这条旁路。
- 如果先把 $B\times T$ 展平，再用当前输入做 BN 统计，也会出现同样的问题。

所以最准确的说法是：

> **从当前序列跨 time 计算统计量，会让早期位置依赖未来。使用固定 running statistics 的 eval 不会；但 BN 的训练 / 推理差异，以及批次和 padding 的处理，仍要额外考虑。**

推理时 batch size 1 并不意味着 BatchNorm 一定报错：在 eval mode 它可以使用 running statistics。真正的问题是这些统计来自训练分布，不是当前 token 自己，而且 train / inference 执行的是两套不同函数。

</details>

</details>

<details class="interview" markdown="1">
<summary>3. Pre-LN 和 Post-LN 放在哪里？为什么 Pre-LN 更稳？</summary>

**先会写结构**

<pre><code>Post-LN（2017 原版）             Pre-LN（现代常见）
x = LN(x + Attn(x))             x = x + Attn(LN(x))
x = LN(x + FFN(x))              x = x + FFN(LN(x))
                                 ...
                                 x = LN(x)   ← final LN</code></pre>

**参考回答**

> Post-LN 把 LayerNorm 放在残差相加之后，因此残差主干的梯度每层都要穿过一次 LN。Pre-LN 把 LN 移进分支，主干保留直接的 identity path；每个 block 的 Jacobian 都显式包含 identity 项，所以深层梯度传播更稳定。代价是残差流本身不被逐层归一化，本文所示的标准 Pre-LN 配方在所有 block 后使用 final LN。

<details markdown="1">
<summary><b>深挖</b>：用 Jacobian 看 identity path</summary>

忽略多分支细节，Post-LN 写成

$$
x_{\ell+1}=\operatorname{LN}\big(x_\ell+f_\ell(x_\ell)\big).
$$

它的 Jacobian 是

$$
\frac{\partial x_{\ell+1}}{\partial x_\ell}
=
J_{\operatorname{LN}}\big(I+J_{f_\ell}\big).
$$

跨很多层时，梯度反复乘上 $J_{\operatorname{LN}}$。这不代表梯度必然逐层缩小，但主路径不再是纯恒等映射，深层训练也就更依赖初始化、残差缩放（residual scaling）和学习率预热（learning-rate warmup）。

Pre-LN 写成

$$
x_{\ell+1}=x_\ell+f_\ell\big(\operatorname{LN}(x_\ell)\big),
$$

于是

$$
\frac{\partial x_{\ell+1}}{\partial x_\ell}
=
I+J_{f_\ell}J_{\operatorname{LN}}.
$$

即使分支梯度很小，$I$ 仍提供一条直接路径。更严谨的说法是 Pre-LN **显著降低**深层训练对 warmup 的依赖，而不是保证所有配置都完全不需要 warmup。[Xiong 等（2020）](https://arxiv.org/abs/2002.04745)用 mean-field 分析得出：初始化时，Post-LN 靠近输出层的参数期望梯度较大，warmup 能避免初期更新过猛；Pre-LN 的梯度在初始化时表现良好，他们的实验里去掉 warmup 也能训练。这是论文设定下的结论，不是所有配置都“必须 / 不必 warmup”的定理。

Pre-LN 也有取舍：残差流尺度会增长，后期层的增量相对主干可能越来越小，产生“有效深度（effective depth）”不足的问题。final LN 控制输出尺度，并不能自动解决所有表达效率问题。

</details>

</details>

<details class="interview" markdown="1">
<summary>4. RMSNorm 为什么只做 re-scaling 也能工作？</summary>

**快速学习**

LayerNorm 做两件事：

$$
x\longmapsto x-\mu
\quad\text{（re-centering）},
\qquad
x\longmapsto \frac{x}{\sqrt{\operatorname{Var}(x)+\epsilon}}
\quad\text{（re-scaling）}.
$$

RMSNorm 去掉减均值，通常也不使用 $\beta$，只保留

$$
x\longmapsto
\frac{x}{\sqrt{\frac{1}{d}\sum_jx_j^2+\epsilon}}\odot\gamma.
$$

它在现代 LLM 中效果很好，这提示在很多场景里，控制向量长度和子层输入尺度比强制每个 token 的特征均值为 0 更重要。

**参考回答**

> RMSNorm 保留了 LayerNorm 的尺度控制和可学习 gain，但去掉 mean subtraction 与 bias。它少一次均值归约，计算和通信更简单；实践上质量通常不受明显影响，说明 re-scaling 往往比 re-centering 更关键。

<details markdown="1">
<summary><b>深挖</b>：能否由 RMSNorm 成功推出“均值完全没用”？</summary>

不能。RMSNorm 的成功是很强的经验信号，但不是数学证明。LayerNorm 的分母是标准差，

$$
\sqrt{\frac{1}{d}\sum_j(x_j-\mu)^2+\epsilon},
$$

RMSNorm 的分母是二阶矩加 epsilon 后的平方根，

$$
\sqrt{\frac{1}{d}\sum_jx_j^2+\epsilon}.
$$

判断“均值小不小”，要和向量本身的尺度比。由 $\mathbb E[x^2]=\operatorname{Var}(x)+\mu^2$ 可知，只有 $\mu^2\ll\operatorname{Var}(x)+\epsilon$ 时，两个分母才接近；输出还差了一步减均值。

比如 `[0.000001,0.000003]` 的均值已经很小，但忽略 epsilon，LN 仍输出 `[-1,1]`，RMSNorm 却约为 `[0.447,1.342]`。把输入一起缩小，并不会让这个区别消失。均值恰好为 0、epsilon 和 affine 设置也一致时，两个公式才重合；模型如何适应非零均值，仍是训练和架构的问题，不能只从公式推断质量。

工程上 RMSNorm 的主要收益是少算一次 mean reduction，并减少相关的同步与内存流量。实现时平方和通常使用 fp32 accumulation，避免 bf16 / fp16 的数值误差。

</details>

</details>

## 现代 LLM 还在哪儿加 norm：QK-norm 与前后两次 norm {#qk-norm}

<!-- path:optional -->

Pre-LN 管住了送进子层的 $x$，但 attention 里还有一个会自己涨起来的量：logit $q\cdot k/\sqrt{d_k}$。$x$ 被归一化了，$q=xW_Q$、$k=xW_K$ 的长度却还跟着投影权重走。

为看清放大倍数，先用**未缩放的点积**算两次 softmax。这里暂时不除以 $\sqrt{d_k}$，除回去后，概率也会变。$q=[2,1]$，两个 key 是 $[1,0]$ 和 $[0,1]$，分数是 2 和 1，softmax 约为 `[0.731, 0.269]`。

训练中如果 $W_Q$、$W_K$ 各自整体变大 3 倍，$q=[6,3]$，key 变成 $[3,0]$ 和 $[0,3]$，分数是 18 和 9。分数差从 1 变成 9，softmax 约为 `[0.99988, 0.00012]`，几乎是 one-hot，经 softmax 传回分数的梯度也变得很小（推导见[多头注意力](multi-head-attention.md#sqrtd_k)）。[ViT-22B](https://arxiv.org/abs/2302.05442) 报告过这种情况：attention logit 变得极大，注意力熵接近 0，训练几千步后 loss 发散。

一种做法是把归一化放到投影之后、点积之前，称为 **QK-norm**。这里用 RMSNorm，分别归一化每个头的 $q$ 和 $k$，两边各有一组可学习的增益（gain）：

$$
\hat q=\operatorname{RMSNorm}(q),\qquad
\hat k=\operatorname{RMSNorm}(k),\qquad
s=\frac{\hat q\cdot\hat k}{\sqrt{d_k}}.
$$

现在把分母 $\sqrt{d_k}$ 放回来。还是这两个维度，先令增益为 1、$\epsilon=0$。$[2,1]$ 的均方根是 $\sqrt{2.5}$，归一化后约为 $[1.265,0.632]$。第一个 key 变成 $[\sqrt2,0]$，和它做点积再除以 $\sqrt2$，分数就是 1.265；第二个同理，得 0.632。把原来的 $q,k$ 都放大三倍，均方根也各自放大三倍，两个分数不变。

这时两个向量的长度都是 $\sqrt2$。推广到 $d_k$ 维，gain 为 1 时 $\|\hat q\|=\|\hat k\|=\sqrt{d_k}$，由柯西–施瓦茨不等式得 $|s|\le\sqrt{d_k}$；$d_k=128$ 时上界约 11.3。

这阻止了投影范数整体放大带来的 logit 膨胀，但不代表分数只能靠 gain 变大：即使 gain 固定，q、k 的方向更接近也会抬高分数；学习 gain 还可以改变上界。这两种变化都没有“一定很慢”的保证。RoPE 是旋转，不改变向量长度，所以这个上界和 norm 放在 RoPE 前后无关；[Gemma 3 的 Transformers 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/modeling_gemma3.py)放在 RoPE 之前。

[Qwen3 技术报告](https://arxiv.org/abs/2505.09388)写明去掉 Qwen2 的 QKV bias、引入 QK-Norm，是为了训练稳定；[Gemma 3 技术报告](https://arxiv.org/abs/2503.19786) §2 用 QK-norm 替换了 Gemma 2 的 soft-capping。soft-capping 用 $c\tanh(s/c)$ 把分数压在 $(-c,c)$ 里，是事后截住；QK-norm 从源头限制 $q$、$k$ 的长度。

**前后两次 norm。** Gemma 3 在每个子层的前后各放一个 RMSNorm：

$$
h=x+\operatorname{Norm}_{\text{post}}\big(\operatorname{Attn}(\operatorname{Norm}_{\text{pre}}(x))\big),
$$

FFN 也一样。这里的 post-norm 只作用在**分支输出**上，加回残差之后不再归一化，所以主干仍保留上面 Pre-LN 的 identity path。它和 2017 年那种把“残差加和”整体归一化的 Post-LN 名字相同、位置不同，可以理解为限制每个子层写回残差流的更新尺度。

## 怎样选择归一化方法 {#_4}

<!-- path:step -->

| 场景 | 用什么 | 为什么 |
| --- | --- | --- |
| CNN 图像分类，有足够统计样本 | **BatchNorm** 是常见基线 | 按 channel 统计；有效样本还包括空间位置，不只看 batch size |
| 自回归 Transformer | 常用 **LayerNorm / RMSNorm** | 按 token 的特征统计，不把未来位置或同行样本混进来 |
| RNN / LSTM | 可比较 **LayerNorm** | 每个时间步独立归一化；仍要检查放在门控前还是后 |
| 小 batch 的检测、分割 | 可比较 **GroupNorm / LayerNorm** | 不依赖批统计，但分组和归一化轴仍需与架构匹配 |
| 强化学习、在线学习 | **LayerNorm** 可作为基线 | 不维护批均值；分布变化并不意味着 BatchNorm 在所有 RL 方法中都不可用 |
| 不允许跨样本耦合的目标 | 使用样本内的统计量 | 先看目标约束，再选 LN、GN 或其他方案，不能只按任务名字决定 |

一句判据：**只要「同一个输入在不同批次里应该得到同一个输出」是硬要求，就不要让 normalization 使用 batch statistics。**

现代大模型常进一步选择 RMSNorm。少做均值中心化可以简化计算，但实际速度和同步次数还取决于融合 kernel 与张量切分，不能只数公式里的求和号。

<details markdown="1">
<summary><b>补充</b>：为什么 internal covariate shift 不是完整解释？</summary>

原论文的说法是减少 internal covariate shift。后来 [How Does Batch Normalization Help Optimization?](https://arxiv.org/abs/1805.11604) 用实验反驳了这个解释——他们在 BN 之后人为注入分布噪声，训练依然又快又稳。

更稳妥的表述是：归一化降低了模型对参数尺度的敏感度，并经常让 loss landscape 与梯度更平滑，从而改善优化；这不是对任意网络全局条件数的无条件保证。

还有一个值得分清的性质：忽略 epsilon、统计量非零且 $\alpha>0$，并从当前输入重算统计量时，$\text{Norm}(\alpha Wx)=\text{Norm}(Wx)$。这是对输入整体正向缩放的不变性，不是说任意改动权重都不影响网络。使用固定 running statistics 的 BatchNorm eval 不满足这个前提。保留 epsilon 时通常只有近似关系；Norm 自己的 $\gamma$ 是否做 weight decay，又是单独的优化选择，不能从这个等式直接推出。

</details>

## 动手验证 {#_5}

<!-- path:optional -->

[`../code/norm_compare.py`](../code/norm_compare.py) 用同一批激活比较统计轴，再检查三个不同情况：`[1,C]` 的 BatchNorm 训练前向会报错；eval 使用 running statistics 可以运行；`[1,C,L]` 在 `L>1` 时也能训练，但统计会跨时间。不要把这三件事都概括成“小 batch 不能用”。

图由 [`../code/make_norm_figures.py`](../code/make_norm_figures.py) 生成。

## 自检 {#_6}

<div class="taste-check">
  <strong>如果真的理解了，你应该能解释：</strong>
  <ol>
    <li>对 $B\times T\times d$ 的激活，LayerNorm 沿哪条轴统计？ <span class="qa-given">题设：$B$ 是批大小，$T$ 是序列长度，$d$ 是隐藏层宽度。调用的是 LayerNorm(d)。</span></li>
    <li>为什么“BatchNorm 一定泄漏未来”不够严谨？什么实现会真的泄漏？</li>
    <li>写出 Pre-LN 与 Post-LN，并指出 final LN 在哪里。</li>
    <li>为什么 Pre-LN 的 Jacobian 里有一条 identity path？</li>
    <li>RMSNorm 去掉了什么？它的成功能否证明 re-centering 永远没用？</li>
  </ol>
</div>

## 继续阅读 {#_7}

归一化让每层输入的尺度可控；深度能训练，还要靠[残差连接](residual-connections.md)。两篇都读过后，接着看 [FFN 与 SwiGLU](ffn-and-gates.md)，再把零件拼成[原版 Transformer](vanilla-transformer.md)。

## 回头看这四个问题 {#30-mental-model}

| 概念 | 一句话记忆 | 关键词 |
| --- | --- | --- |
| 为什么归一化 | 让每个 sublayer 看到尺度可预测的输入，使优化对参数尺度不那么敏感 | stable activations · conditioning · larger learning rate |
| 为什么不用 BatchNorm | 一个 token 的表示不应依赖 batch 里的其他样本或未来位置 | variable length · padding · train/eval mismatch · causality |
| Pre-LN vs Post-LN | Pre-LN 把 Norm 移出残差主干，留下 identity gradient path | $I+J_fJ_{\mathrm{LN}}$ · final LN |
| RMSNorm | 保留 re-scaling，去掉 re-centering | RMS only · no mean subtraction · cheaper reduction |

> **Normalization 要控制的是送进每个子层的数值尺度，让深网络更容易优化；它并不要求所有表示永久保持“均值 0、方差 1”。**
