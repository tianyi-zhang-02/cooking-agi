# FFN 与 SwiGLU：Attention 之后还在算什么？

**中文** · [English](ffn-and-gates.en.md)

> 最近审阅：2026-10 · 前置：[多头注意力](multi-head-attention.md)、[残差连接](residual-connections.md)

你在站头（车站）记 71 路准不准：头一班晚了 2 分钟，第二班早了 3 分钟。本子上画两栏，“晚”和“早”，不归这一栏的就填 0，两栏加起来就是差了几分钟。**早到的那班，“晚”栏里要是照写 −3，会怎么样？**

![上面是时间线，第二班车比时刻表早 3 分钟，头一班晚 2 分钟。下面两张表：左边不归这一栏的填 0，两班各差 2 分钟和 3 分钟；右边照写负数，两栏一加都是 0](../assets/scene-bus-log.svg)

−3 和 3 抵掉，本子上写着差 0 分钟。头一班也一样，2 和 −2 加起来还是 0。两班明明都不准，却一点也看不出来。**光多画一栏不够，还得有“填 0”这一步。**

Transformer 里的 FFN 也离不开这一步。画 Transformer 时，attention 往往占了最显眼的位置，FFN 却只是旁边一个小方框。但这个方框通常有不少参数和计算。它不会再去读一遍上下文，只对每个位置已经拿到的表示做非线性变换。

下面只看一个 token，省略 batch、bias 和 norm，使用列向量约定。

## 为什么先升维，再降回来？

<!-- path:step -->

普通两层 FFN 可以写作

$$
z=W_{\mathrm{up}}x,\qquad
y=W_{\mathrm{down}}\phi(z),
$$

其中 $x\in\mathbb R^d$，$W_{\mathrm{up}}\in\mathbb R^{h\times d}$，$W_{\mathrm{down}}\in\mathbb R^{d\times h}$。第一步构造更多中间特征，非线性改变特征组合，最后映射回 residual stream 的维度。

如果去掉 $\phi$，两个矩阵可以合成一个矩阵，整体还是线性变换。增大中间宽度并不会凭空产生非线性能力。

用一维输入、两个中间特征算一次。令 $W_{\mathrm{up}}=[1,\,-1]^\top$，$W_{\mathrm{down}}=[1,\ 1]$，$\phi=\operatorname{ReLU}$：

| 输入 $x$ | $z=W_{\mathrm{up}}x$ | $\operatorname{ReLU}(z)$ | 输出 $y$ | 去掉 ReLU 的输出 |
| ---: | --- | --- | ---: | ---: |
| 2 | [2, −2] | [2, 0] | 2 | 0 |
| −3 | [−3, 3] | [0, 3] | 3 | 0 |

带 ReLU 时，这个 FFN 算的是 $\lvert x\rvert$：一个中间特征管正半轴，另一个管负半轴。去掉 ReLU，$W_{\mathrm{down}}W_{\mathrm{up}}=1-1=0$，任何输入都输出 0；换一组权重也只能合成一条过原点的直线 $y=ax$，折不出 $\lvert x\rvert$ 那样的拐角。

不同 token 使用同一组 FFN 权重，但在普通 dense FFN 内彼此不直接交换信息。上下文已经通过之前的 attention 进入当前向量。“逐位置计算”不等于“没有上下文”。

> 把“晚了几分钟”记作 $x$，头一班是 2，第二班是 −3，就是上面这张表。“填 0”是 ReLU，两栏相加是 $W_{\mathrm{down}}$。每班车各填一行，栏目却共用一套，token 之间也是这样。
>
> 真实的 FFN 往往有几千个中间特征，每个记什么是训练出来的，多半叫不出名字。下面的 SwiGLU 也不填 0，而是另算一个数，去乘这一栏。

## SwiGLU 多了一条会随输入变化的通路

<!-- path:step -->

一种无 bias 的写法是：

$$
g=W_gx,\quad u=W_ux,\quad
h=\operatorname{SiLU}(g)\odot u,\quad
y=W_dh,
$$

$$
\operatorname{SiLU}(z)=z\sigma(z).
$$

两条投影分别产生门控分支和内容分支，再逐元素相乘。这里的 gate 不是概率，也不一定在 0 到 1 之间：SiLU 可能为负，也可能大于 1。不要把它理解成“选中某个 expert”的离散路由。

[GLU Variants](https://arxiv.org/abs/2002.05202)比较了包括 SwiGLU 在内的几种门控 FFN。论文里的效果是在特定训练设置和预算下测得的；换到自己的模型时，还需要检查训练配置和计算预算是否可比，不能只换激活函数就预期得到同样的提升。

## 跟着两个中间特征算一次

<!-- path:step -->

为了单独看门控，假设投影后 $g=[0,1]$，$u=[3,2]$：

| 中间维度 | gate 分支 | SiLU | 内容分支 | 相乘结果 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 3 | 0 |
| 2 | 1 | 0.7311 | 2 | 1.4621 |

<!-- path:result -->

若 $W_d=[1,-1]$，则标量输出约为 -1.4621。这个小例子把输出维度缩成 1，真实 block 会回到 $d$。

手写 SiLU 时，若 $x<0$，把分子分母同乘 $e^x$，得到 $xe^x/(1+e^x)$。这样输入 $-710$ 时，就不必计算会溢出的 $e^{710}$。

```python
import math

def silu(value):
    if value < 0:
        exp_value = math.exp(value)
        return value * exp_value / (1 + exp_value)
    return value / (1 + math.exp(-value))

gate = [0.0, 1.0]
content = [3.0, 2.0]
hidden = [silu(gate_value) * content_value
          for gate_value, content_value in zip(gate, content)]
output = hidden[0] - hidden[1]
assert math.isclose(output, -1.4621171572600098)
```

第一维输出为 0，不代表这一维永远收不到训练信号。设传回 $h$ 的上游梯度为 $\delta=\partial\mathcal L/\partial h$，则

$$
\frac{\partial\mathcal L}{\partial u}
=\delta\odot\operatorname{SiLU}(g),\qquad
\frac{\partial\mathcal L}{\partial g}
=\delta\odot u\odot\operatorname{SiLU}'(g).
$$

因为 $\operatorname{SiLU}'(0)=1/2$，当 $u=3,\delta=1$ 时，gate 梯度为 1.5。内容分支这一刻的梯度为 0，gate 分支却仍能更新。因此，这次前向输出为零，并不表示这个特征以后都会被关闭。

<!-- widget:step-swiglu -->

## 三个矩阵，参数预算怎么比？

<!-- path:step -->

忽略 bias，普通 FFN 有 $2dh$ 个参数，SwiGLU 有 $3dh_g$。如果普通 FFN 的宽度是 $4d$，相同矩阵参数预算下：

$$
2d(4d)=3dh_g\quad\Rightarrow\quad h_g=\frac83d.
$$

<!-- path:result -->

例如 $d=12$：普通宽度 48，门控宽度 32，二者都是 1152 个参数。真实实现还会为硬件对齐调整宽度。

因此“换成三个矩阵”不必然增加总参数；反过来，若保持中间宽度相同，它确实更贵。比较方法要交代宽度、参数量和计算预算，否则可能把更多算力误当成结构优势。

## 从 dense FFN 到 MoE，哪件事又变了？

<!-- path:optional -->

SwiGLU 的门在特征维度上做连续调制。MoE 的 router 则为 token 选择哪些 expert FFN 执行；expert 内部也可以使用 SwiGLU。这是两层不同的选择。

| 机制 | 处理什么 | 主要限制 |
| --- | --- | --- |
| Attention | 位置之间的信息组合 | 长度、缓存与读写成本 |
| Dense FFN / SwiGLU | 当前 token 的通道变换 | 中间激活、矩阵计算 |
| MoE routing | 分配 token 到部分 expert | 负载、通信与路由稳定性 |

想继续读，去 [MoE 专题](../moe/README.md)。自己实现 FFN 时，检查步骤很直接：核对 shape、确认非线性位置、对小输入做数值梯度检查，再比较等预算下的任务质量和耗时。
