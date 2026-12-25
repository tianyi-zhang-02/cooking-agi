# 从线性模型到神经网络

**中文** · [English](from-linear-to-neural.en.md)

[上次那家咖啡店](../learn/start-small.md#next-six)，一杯等了 2 分钟，两杯等了 4 分钟，三杯却只等了 **5 分钟**。按每杯 2 分钟算，前两单都对，第三单多报了 1 分钟。

你可能想把每杯的时间调短一点。试试每杯 1.8 分钟：第三单报 5.4 分钟，确实更近了。可前两单也跟着变成了 1.8 和 3.6 分钟。**有没有办法只改第三单，前两单原样不动？**

## 多出来的杯数，单独算 {#coffee-order}

<!-- path:step -->

从一杯加到两杯，多等了 2 分钟。从两杯加到三杯，只多等了 1 分钟。原来的模型是条直线，每加一杯都得多算同样长的时间。就算再加一笔固定的备料时间，也改不了这一点。

试着在小票上添一栏：「超过两杯的部分」。一杯、两杯都填 0，三杯填 1。先按每杯 2 分钟算，再把这一栏里的数当作要减掉的分钟数。

<div class="compact-table" markdown="1">

| 杯数 | 原估计（分） | 减去（分） | 新估计（分） |
| --- | --- | --- | --- |
| 1 | 2 | 0 | 2 |
| 2 | 4 | 0 | 4 |
| 3 | 6 | 1 | 5 |

</div>

<!-- path:turn -->

**换成四杯呢？** 先在纸上填完第四行，再看答案。

<details markdown="1">
<summary>第四行怎么算？为什么一杯时不会多加一分钟？</summary>

四杯先算 8 分钟，超过两杯的有 2 杯，所以报 **6 分钟**。这只是按新规则猜的，还没有第四张小票来验证。

一杯时，直接拿 1 减 2 会得到 −1。可「超过两杯的部分」最少是 0，所以负数都写成 0，正数照抄。用公式写就是 $\operatorname{ReLU}(z)=\max(0,z)$。

</details>

把负数改成 0，其余数保留，这个操作叫 **ReLU**。把杯数记作 $x$。算到一半，手里有两个数：总杯数 $h_1$ 和超过两杯的杯数 $h_2$。把它们排在一起，就是一个只有两个单元的**隐藏层**（hidden layer）。杯数不会是负数，所以第一项经过 ReLU 仍是原来的杯数。

$$
\begin{aligned}
h_1 &= \operatorname{ReLU}(x), \\
h_2 &= \operatorname{ReLU}(x-2), \\
\hat t &= 2h_1-h_2.
\end{aligned}
$$

最后一行叫**输出层**（output layer），把这两个数换成分钟。代入三杯，隐藏层给出的是 $(3,1)$，输出层算出 $2\times3-1=5$。只看最后一行，还是加权求和。能让直线在两杯处拐弯的，是第二个单元从这里开始才会有正的输出。

**可这几个数都是我们填的，机器学了什么？** 到目前为止，什么也没学。先把最后一行改成 $2h_1+w h_2$，让模型自己调 $w$。如果 $w$ 从 0 开始，看到第三张小票后，该往正调还是往负调？

<!-- widget:coffee-receipt -->

<details markdown="1">
<summary>用上一课的梯度下降，亲手调一次</summary>

三杯时 $h_2=1$。起初报 6 分钟，实际只等了 5 分钟，所以要把 $w$ 调小。只用这一单，取误差的平方做损失：

$$
\begin{aligned}
L(w)&=(6+w-5)^2\\
    &=(1+w)^2,\\
L'(w)&=2(1+w).
\end{aligned}
$$

在 $w=0$ 处，梯度是 2。学习率取 0.25，更新一次，$w=0-0.25\times2=-0.5$。再算三杯，预测从 6 变成 5.5 分钟，损失从 1 降到 0.25。前两单的 $h_2$ 都是 0，乘上任何 $w$ 都是 0。

只调 $w$，拐点仍是我们定的。把 $h_2$ 写成 $\operatorname{ReLU}(ax+b)$，让 $a$ 和 $b$ 也参与训练，拐点就可以跟着数据移动了。至于它最后会停在哪儿，还得看数据和训练过程。

</details>

这次我们用第三张小票改了模型，就不能再拿它当没见过的考题了。**试着讲给别人听：** 为什么改 $w$ 不影响前两单？为什么还得再等几张新小票？

能回答这两个问题，就可以接着看[下一篇：怎么把「两杯冰拿铁」交给模型](core/tokenization.md)。想弄清机器怎么学会自己找拐点，下面从直线开始推，最后用四个点和一张交互图看隐藏层做了什么。

## 隐藏层算什么，输出层算什么？ {#_2}

<!-- path:step -->

回到刚才的三杯咖啡。隐藏层算出了「总共 3 杯，超出 1 杯」。同样这两个数，接不同的输出层，就能回答不同的问题。

- 「还要等几分钟？」要的是一个数，这叫**回归**（regression）。用刚才的权重，直接算出 5 分钟。
- 「会不会等超过 5 分钟？」要的是一个判断，这叫**分类**（classification）。可以把这两个数交给一个线性分类头，接上 sigmoid 来估计概率。这就相当于用隐藏层学到的特征做逻辑回归。

下面先把回归的账算清，再看分类时为什么要换损失函数。逻辑回归和两层网络都有只用 NumPy 的实现。

## 一条直线能拟合哪些数据？ {#_3}

<!-- path:step -->

给备料留 $b$ 分钟，每杯再用 $w$ 分钟，预测就是 $wx+b$。这里的 $b$ 叫**偏置**（bias）。如果还知道拿铁有几杯，可以给它单独配一个权重。把这些输入写成一列 $\mathbf{x}$，对应的权重写成 $\mathbf{w}$。下面的 $\hat y$ 就是刚才的预计用时，$n$ 是输入特征的个数：

$$\hat{y} = \mathbf{w}^\top \mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b, \qquad \mathbf{x}, \mathbf{w} \in \mathbb{R}^n$$

一张小票写成一行，把多张小票叠起来就是矩阵 $X$。在每行末尾补一个 1，就能把偏置 $b$ 算作最后一项权重。比如下面三行的第一列是杯数，第二列都是 1：

$$
X=\begin{bmatrix}1&1\\2&1\\3&1\end{bmatrix},\quad
\mathbf y=\begin{bmatrix}2\\4\\5\end{bmatrix}.
$$

<details markdown="1">
<summary>如果坚持只画一条直线，哪条线的平方误差最小？</summary>

用平方损失 $\mathcal{L} = \frac{1}{2}\sum_k (y_k - \hat y_k)^2$。跟上一课的均方误差相比，这里只是换了常数倍，最优解不变。每张小票的误差都要乘上对应的特征，再把各行加起来。把这几步合写成矩阵乘法，令梯度为零，若 $X$ 列满秩，就得到最小二乘解（least squares）：

$$
\begin{gathered}
\nabla_{\mathbf w}\mathcal L = X^\top(X\mathbf w-\mathbf y),\\
X^\top(X\mathbf w-\mathbf y) = 0,\\
X^\top X\mathbf w = X^\top\mathbf y,\\
\hat{\mathbf w} = (X^\top X)^{-1}X^\top\mathbf y.
\end{gathered}
$$

代入三张小票，得到 $14w+6b=25$ 和 $6w+3b=11$。第二式乘 2，从第一式里减掉它，就剩 $2w=3$。所以 $w=1.5$、$b=2/3$。留意：这里允许有偏置，跟上一课把偏置固定在 0 的模型不同。

三单分别报约 2.17、3.67、5.17 分钟。直线在三个点之间做了折中。就算已经找到了平方误差最小的那条直线，也没法同时穿过这三个点。

如果特征线性相关，$X^\top X$ 就不可逆，可以用伪逆求最小范数解。实际代码通常用 QR / SVD 最小二乘求解器，不显式计算逆矩阵。

</details>

换个问题。收银机只想提醒顾客「可能要等超过 5 分钟」。这时要的是**是或否**，也就是二分类（binary classification）。可以拿预计分钟数减 5 当分数，把这个常数并进偏置。分数大于 0 就提醒，等于 0 的位置正好是分界：

$$\{\mathbf{x} : \mathbf{w}^\top \mathbf{x} + b = 0\}$$

只有杯数时，分界是数轴上的一个点。再加一个输入，比如前面排了几单，分界就变成了一条直线。三个输入时是一张平面，统称**超平面**（hyperplane）。

预测分钟数时，直线的斜率固定。用同一组输入做分类时，线性分数的等值面也是平的。
{: .keypoint }

## 加入交互项后还算线性吗？ {#_4}

<!-- path:step -->

假设第一杯拿铁要单独打奶泡，但再点几杯可以一起打。杯数对等待时间的影响可能跟饮品种类有关。令 $x_1$ 是杯数，$x_2$ 表示是不是整单拿铁（是 1，否 0）。多放一项 $x_1x_2$，就能给两类订单不同的斜率：

$$\hat{y} = w_1 x_1 + w_2 x_2 + w_3 \underbrace{x_1 x_2}_{\text{交互项}} + b$$

当 $x_2=0$ 时，每多一杯加 $w_1$ 分钟；当 $x_2=1$ 时，变成 $w_1+w_3$。所以「线性」得看是对谁说的。

- **看参数**：先算好这三列，再对它们加权求和。统计里仍叫线性回归（linear regression），设计矩阵列满秩时照样可以用上面的闭式解。
- **看原始输入**：如果 $w_3\ne0$，两个变量乘在一起，整体就不再是仿射函数。若两项输入都连续，令分数为 0 通常得到双曲线，也可能退化成相交的直线。

发生了什么？你其实手动构造了一个特征映射

$$\phi(x_1, x_2) = (x_1,\; x_2,\; x_1 x_2)$$

在这三个特征上，分类边界还是一个平面。把 $x_1x_2$ 代回去，从原来的两个坐标看，边界就可能弯起来。类似地，加入 $x_1^2$ 能画出抛物线，加入 $x_1^2+x_2^2$ 能画出圆。多项式回归和核支持向量机（kernel SVM）都可以从这个角度理解：**先选特征映射，再做线性组合**。

不过，「超过两杯」和「杯数乘饮品种类」都是我们想出来的。能不能让模型自己找有用的组合？先看看给输出加个函数够不够。

## 分数变成概率，分界会变吗？ {#sigmoid}

<!-- path:step -->

先算同一个线性分数，再压成概率：

$$z = \mathbf{w}^\top \mathbf{x} + b, \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

顾客问的是「会不会等超过 5 分钟」。这次直接学一个分类分数 $z$，用 sigmoid 把它变成模型对「会」的概率估计。**阈值取 0.5 时，分界不动**：$\sigma(z)=0.5\iff z=0$。改用其他固定阈值，也只是在挑另一个等分面。概率估得准不准，还要用新订单检查。

### 那 sigmoid 到底解决什么 {#sigmoid_1}

要看它和什么损失搭配。假设直接让原始分数拟合 0/1 标签，用平方误差训练。一个样本的 $z=100$，标签是 1，虽然已经分对了，残差仍有 99。**已经分对的点也可能主导训练**。

换成 sigmoid + 交叉熵：

$$\mathcal{L} = -\big[\, y \log \sigma(z) + (1-y)\log(1 - \sigma(z)) \,\big]$$

推一遍梯度。先记住 sigmoid 的一个漂亮性质：

$$\sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big)$$

代入链式法则，令 $s = \sigma(z)$：

$$\frac{\partial \mathcal{L}}{\partial s} = -\frac{y}{s} + \frac{1-y}{1-s} = \frac{s - y}{s(1-s)}$$

$$\frac{\partial \mathcal{L}}{\partial z} = \frac{\partial \mathcal{L}}{\partial s}\cdot \sigma'(z) = \frac{s-y}{s(1-s)} \cdot s(1-s) = \boxed{\;s - y\;}$$

分母被 $\sigma'$ 完全约掉，只剩**预测减真值**：

$$\nabla_{\mathbf{w}} \mathcal{L} = (\sigma(z) - y)\,\mathbf{x}, \qquad \frac{\partial \mathcal{L}}{\partial b} = \sigma(z) - y$$

这就是二分类里常用 sigmoid 配交叉熵的一个原因：

- 分对的远点 $\sigma(100) \approx 1$，$s - y \approx 0$ —— **对梯度的贡献接近零**。
- 分错的点 $\sigma(-10) \approx 0$ 而 $y=1$，$s - y \approx -1$ —— **对 logit 的梯度仍接近 $-1$**，不会因为额外乘上 sigmoid 导数而趋零。更上游的参数梯度仍取决于输入和各层的 Jacobian，不能据此保证它们都不衰减。

如果 sigmoid 后面改接 MSE，梯度会多出一个 $\sigma'(z)$ 因子，在饱和区趋近 0，分错的点反而很难更新。对这里的线性 logistic regression，交叉熵关于参数是**凸的**，但不自动保证唯一或有限的最优解：特征共线可能带来多解；完全可分的数据上，无正则的参数还可能越长越大。换成多层网络后，也不能沿用这个凸性结论。

![sigmoid 及其导数](assets/sigmoid.svg)

$\sigma'$ 在 $z=0$ 处最大（$0.25$），两端趋近 $0$——这是**梯度消失**的一个重要来源，也是后来隐藏层多改用 ReLU 的主要原因之一。

### Python：从零写一遍 {#python}

只用 numpy，梯度是上面推出来的那一行。

```python
import numpy as np

def sigmoid(values):
    values = np.asarray(values, dtype=float)
    return np.exp(-np.logaddexp(0.0, -values))

def fit_logistic(X, y, lr=0.1, steps=2000):
    """X: (N, d)   y: (N,) in {0, 1}"""
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(steps):
        s = sigmoid(X @ w + b)          # (N,)
        err = s - y                     # 就是 dL/dz —— 全部推导浓缩成这一行
        w -= lr * (X.T @ err) / len(y)
        b -= lr * err.mean()
    return w, b
```

## 四个函数，分别用在哪儿？ {#_5}

<!-- path:optional -->

$$
\boxed{
\begin{aligned}
\text{Sigmoid}&:\text{独立的软开关或二分类概率}\\
\text{Softmax}&:\text{在多个选项之间分配总量为 1 的概率}\\
\text{ReLU}&:\text{给隐藏层引入分段线性非线性}\\
\text{Tanh}&:\text{产生带正负方向的有界状态}
\end{aligned}}
$$

| 函数 | 怎样处理输入 | 输出范围 | 输出和为 1？ | 导数 / Jacobian | 典型角色 |
| --- | --- | --- | --- | --- | --- |
| Sigmoid | 逐元素 | $(0,1)$ | 否 | $\sigma(x)(1-\sigma(x))$ | 二分类、多标签、gate |
| Softmax | 一个向量联合归一化 | 每项 $(0,1)$ | **是** | $p_i(\delta_{ij}-p_j)$ | 多分类、attention、词表分布 |
| ReLU | 逐元素 | $[0,\infty)$ | 否 | $\mathbf 1[x>0]$（$x=0$ 取约定的 subgradient） | 隐藏层非线性 |
| Tanh | 逐元素 | $(-1,1)$ | 否 | $1-\tanh^2(x)$ | RNN state、LSTM candidate |

比如一杯咖啡可以同时「加奶」和「少冰」，这两个选项不用争一个名额。用两个 sigmoid，就能分别给出概率。换成「选一个杯型」，小杯、中杯、大杯三选一，用 softmax 把总共 100% 分给它们。Sigmoid、ReLU、tanh 都逐个处理输入；softmax 则要看整组分数。

<details class="interview" markdown="1">
<summary>Sigmoid：什么时候把一个 logit 解释成概率或开关？</summary>

$$
\sigma(x)=\frac{1}{1+e^{-x}},\qquad \sigma'(x)=\sigma(x)(1-\sigma(x)).
$$

$x=0$ 输出 $0.5$；很大的负数趋近 0，很大的正数趋近 1。一个 binary classifier 可以把 $\sigma(z)$ 解释为正类概率；multi-label classifier 则对每个标签独立做 sigmoid，因此“人、汽车、道路”可以同时为真。LSTM 的 forget / input / output gate 也使用它，把每个通道控制在 0 到 1。

代价是饱和：导数最大只有 $0.25$，$|x|$ 很大时趋近 0。因此它适合**输出与门控语义**，而不是现代深层网络的一般隐藏层。

</details>

<details class="interview" markdown="1">
<summary>Tanh：为什么 RNN 状态需要正负都有的有界值？</summary>

$$
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}},\qquad
\tanh'(x)=1-\tanh^2(x),\qquad
\tanh(x)=2\sigma(2x)-1.
$$

Tanh 以 0 为中心，把值压进 $(-1,1)$。普通 RNN 用

$$h_t=\tanh(W_xx_t+W_hh_{t-1}+b),$$

LSTM 用它生成带正负方向的 candidate memory。Sigmoid gate 回答“通过多少”，tanh candidate 回答“写入什么带符号的内容”。它同样会在大绝对值区域饱和，所以不能解决长距离梯度消失；LSTM 真正关键的是 cell-state 的加法通路。

</details>

<details class="interview" markdown="1">
<summary>ReLU：为什么一个简单的 max 能让深层网络不再等价于线性层？</summary>

$$
\operatorname{ReLU}(x)=\max(0,x),\qquad
\operatorname{ReLU}'(x)=\begin{cases}0,&x<0\\1,&x>0.\end{cases}
$$

没有 activation 时，$W_2(W_1x)=(W_2W_1)x$，多层仍是一层线性映射。ReLU 在不同输入区域打开不同的线性路径，使网络成为 piecewise-linear function。正区间的导数为 1，避免了 sigmoid / tanh 的正侧饱和，计算也很便宜。

若一个单元长期落在负区间，输出和梯度都为 0，可能出现 dying ReLU。Leaky ReLU 保留负侧小斜率；现代 Transformer FFN 则更常见 GELU、SiLU 与 SwiGLU。

</details>

<details class="interview" markdown="1">
<summary>Softmax：为什么它不是逐元素 activation？</summary>

$$
p_i=\operatorname{softmax}(z)_i=\frac{e^{z_i}}{\sum_j e^{z_j}},
\qquad \sum_i p_i=1.
$$

Softmax 把整组 logits 变成一个 categorical distribution。$[2,1,0]$ 大约变成 $[0.665,0.245,0.090]$。它用于 mutually exclusive 多分类、attention 每一行的权重，以及语言模型的 next-token distribution。

它对整体平移不变，因此稳定实现先减最大值：

$$
\operatorname{softmax}(z)=\operatorname{softmax}(z-\max_j z_j).
$$

这一步避免 $e^{z_i}$ 上溢但不改变结果。Softmax 本身不是“选最大值”；它保留多个非零权重，只是在 logit 差距很大时趋近 one-hot 并出现饱和。

</details>

### Sigmoid 与 Softmax：独立标签还是互斥选择 {#sigmoid-softmax}

把咖啡换成推荐首页，问题还是那个问题：**能选好几个，还是只能选一个？**

昨晚 11 点，首页展示了 20 篇帖子。用户先点了 2 号，早上又点了 7 号，直到今天晚上 7 点才点开 4 号。其余帖子在 24 小时内都没被点开。

<!-- widget:feed-case -->

**问每篇有没有被点开。** 2、7、4 号都标 1，其他 17 篇标 0。早上 8 点导出数据时，4 号还只能算「待定」。每篇用一个 Sigmoid 预测点击概率，再分别算二元交叉熵（BCE）。这并不要求用户点各篇帖子的行为互相独立。

如果模型给每篇的概率都是 0.1，加起来是 2，意思是预计会点开两篇。这一屏实际点了三篇，并不矛盾。

**改问第一篇点的是哪篇。** 已知这次至少点了一篇，只有 2 号算对。给 20 篇帖子做一次 Softmax，它们就分这一个名额。要是允许一篇都不点，还得给「没点」留一个选项，或者先预测会不会点。

那能不能用 Softmax 预测每篇的点击率？可以，把它用在**同一篇的两个结果**上。设「没点」和「点了」的分数分别是 $a,b$，分子分母同除以 $e^b$：

$$
P(\text{click})=\frac{e^b}{e^a+e^b}
=\frac{1}{1+e^{-(b-a)}}=\sigma(b-a).
$$

概率只取决于分数差。把 `[5, 0]` 改成 `[505, 500]`，答案应该一样。可在 float32 里，直接算 $e^{505}$ 和 $e^{500}$ 都会溢出，最后变成了无穷大除以无穷大。[拿 2 号帖试算一次](hand-write-kit.md#softmax-numerics)。

| 问题 | 输出层 | 原因 |
| --- | --- | --- |
| “图片里有哪些物体？” | 每类独立 Sigmoid + BCE | 人、车、道路可以同时出现，概率不必和为 1 |
| “图片的唯一主类别是什么？” | Softmax + categorical CE | 类别相互竞争，概率总和为 1 |
| “是否为正类？” | 单 logit Sigmoid，或两个 logits 的 Softmax | 二分类时，两类 Softmax 等价于对 logit difference 做 Sigmoid |

### 把四者放回模型 {#_6}

```text
LSTM gates                 → Sigmoid：每个通道通过多少
LSTM candidate / RNN state → Tanh：写入带正负方向的值
Transformer attention      → row-wise Softmax：在 key 之间分配注意力
LM head                    → vocabulary Softmax：下一个 token 的分布
Vanilla Transformer FFN    → ReLU；现代模型多用 GELU / SiLU / SwiGLU
```

Sigmoid 独立压缩每个输入，Softmax 把一组分数归一化为概率，ReLU 将负值置零，Tanh 把有正负之分的状态压缩到 $(-1,1)$。
{: .keypoint }

## 隐藏层怎样学出特征？ {#phi}

<!-- path:step -->

刚才用 sigmoid 做分类时，我们还得自己挑输入。现在让模型先把输入换成一组新特征，再拿它们做分类：

$$\mathbf{h} = \phi(W_1 \mathbf{x} + \mathbf{b}_1), \qquad \hat{y} = \sigma(\mathbf{w}_2^\top \mathbf{h} + b_2)$$

咖啡店里两个单元分别算杯数和额外杯数。写成这里的矩阵，就是 $W_1$ 两行都是 1，偏置分别为 0 和 −2，激活函数选 ReLU。预测分钟数时最后直接加权求和；改成二分类时，再接一个 sigmoid。

一般地，$W_1\in\mathbb R^{m\times n}$ 把 $n$ 个输入交给 $m$ 个单元，$\mathbf h\in\mathbb R^m$ 是它们的输出。这里 $\phi$ 表示逐元素的激活函数，整个隐藏层给出学到的特征。最后一层相当于拿这些特征做逻辑回归。

**$\phi$ 不能省。** 去掉它：

$$W_2(W_1\mathbf{x}) = (W_2 W_1)\mathbf{x} = W'\mathbf{x}$$

把偏置也加回来，新的偏置就是 $W_2\mathbf b_1+\mathbf b_2$。不管叠多少层，都能合并成一次仿射变换。末尾再接 sigmoid，仍然只是逻辑回归。

### 反向传播就是链式法则 {#_7}

沿用上面的结论 $\delta_2 \equiv \partial\mathcal{L}/\partial z_2 = \hat y - y$，往回推一层：

$$\frac{\partial \mathcal{L}}{\partial \mathbf{w}_2} = \delta_2\, \mathbf{h}, \qquad \frac{\partial \mathcal{L}}{\partial b_2} = \delta_2$$

$$\boldsymbol{\delta}_1 = \underbrace{(\delta_2\, \mathbf{w}_2)}_{\text{误差传回来}} \odot \underbrace{\phi'(\mathbf{z}_1)}_{\text{过激活的门}}, \qquad \frac{\partial \mathcal{L}}{\partial W_1} = \boldsymbol{\delta}_1 \mathbf{x}^\top$$

$\odot$ 表示对应位置相乘。对 ReLU，输入为正时导数是 1，为负时是 0，在 0 处不可导，这里的代码约定取 0。回想只有一杯时，第二个单元收到 $1-2=-1$，这张小票给它的输入权重和偏置的梯度都是 0。

把同一套算法用到分类上。想象正方形的四个角，对角同色，相邻异色。无论怎样画一条直线，都分不开这两种颜色：两条对角线的中点重合，直线不可能让同一个中点同时落在两侧。

这是常说的 XOR 问题。下面的代码把同号记为 1，恰好跟标准异或（XOR）的 0 和 1 对调，分界的难度不变。

**手算一步。** 先拿一个已经能分开 XOR 的小网络：2 个隐藏单元，$W_1$ 的两行是 $(1,1)$ 和 $(-1,-1)$，$\mathbf b_1=\mathbf 0$，$\mathbf w_2=(1,1)$，$b_2=-1$。这时 $z_2=|x_1+x_2|-1$。[`why_nonlinear.py`](code/why_nonlinear.py) 里四团的中心在 $(\pm1.5,\pm1.5)$，符号相同的那条对角是正类：$(1.5,1.5)$、$(-1.5,-1.5)$ 得到 $z_2=2$，$(1.5,-1.5)$、$(-1.5,1.5)$ 得到 $-1$，四个中心都分对了。取右上那团的中心 $\mathbf x=(1.5,1.5)$，$y=1$，走一遍：

| 步骤 | 计算 | 结果 |
| --- | --- | --- |
| 前向：隐藏层 | $\mathbf z_1=W_1\mathbf x+\mathbf b_1$，$\mathbf h=\operatorname{ReLU}(\mathbf z_1)$ | $\mathbf z_1=(3,-3)$，$\mathbf h=(3,0)$ |
| 前向：输出 | $z_2=\mathbf w_2^\top\mathbf h+b_2$，$\hat y=\sigma(z_2)$ | $z_2=2$，$\hat y=0.881$，损失 $-\ln 0.881=0.127$ |
| 反向：输出层 | $\delta_2=\hat y-y$，$\partial\mathcal L/\partial\mathbf w_2=\delta_2\mathbf h$ | $\delta_2=-0.119$，$\partial\mathcal L/\partial\mathbf w_2=(-0.358,0)$，$\partial\mathcal L/\partial b_2=-0.119$ |
| 反向：过 ReLU 的门 | $\boldsymbol\delta_1=(\delta_2\mathbf w_2)\odot\mathbb 1[\mathbf z_1>0]$ | $(-0.119,-0.119)\odot(1,0)=(-0.119,0)$ |
| 反向：第一层 | $\partial\mathcal L/\partial W_1=\boldsymbol\delta_1\mathbf x^\top$ | 第一行 $(-0.179,-0.179)$，第二行 $(0,0)$；$\partial\mathcal L/\partial\mathbf b_1=(-0.119,0)$ |

单元 2 的 $z=-3$，门是关的：它的输入权重（$W_1$ 第二行和 $\mathbf b_1$ 第二项）梯度为 0；它的输出权重 $w_{2,2}$ 也因为 $h_2=0$ 拿到 0。这个点完全改不动单元 2，只有单元 1 在学，这就是上面说的「完全掐断」。把这一个点交给下面的 `step`（N = 1），算出的梯度和这张表一样。

```python
def init(n_in, n_hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / n_in), (n_hidden, n_in)),  # He 初始化
            "b1": np.zeros(n_hidden),
            "w2": rng.normal(0, np.sqrt(2 / n_hidden), n_hidden),
            "b2": 0.0}

def step(p, X, y, lr=0.05):
    N = len(y)
    z1 = X @ p["W1"].T + p["b1"]        # (N, m)   前向
    h = np.maximum(z1, 0)              # ReLU
    z2 = h @ p["w2"] + p["b2"]         # (N,)
    yhat = sigmoid(z2)

    d2 = (yhat - y) / N                            # (N,)     反向：还是那一行
    gw2, gb2 = h.T @ d2, d2.sum()
    d1 = np.outer(d2, p["w2"]) * (z1 > 0)          # (N, m)   过 ReLU 的门
    gW1, gb1 = d1.T @ X, d1.sum(0)

    for k, g in (("W1", gW1), ("b1", gb1), ("w2", gw2), ("b2", gb2)):
        p[k] = p[k] - lr * g
    loss = np.mean(np.maximum(z2, 0) - y * z2 + np.log1p(np.exp(-np.abs(z2))))
    return loss, ((z2 > 0) == y).mean()
```

`loss` 直接从 logits 计算普通 BCE 的稳定形式 $\ell(z,y)=\max(z,0)-yz+\log(1+e^{-|z|})$，无需在概率中加 epsilon。它与上面的手算推导一致：$\partial\ell/\partial z=\sigma(z)-y$，对 batch 取平均后就是 `d2 = (yhat - y) / N`。PyTorch 中可用 [`BCEWithLogitsLoss`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BCEWithLogitsLoss.html)；这里返回的 loss 和准确率都对应本次参数更新前的前向结果。

完整可运行版本在 [`code/why_nonlinear.py`](code/why_nonlinear.py)（PyTorch）和 [`code/make_figures.py`](code/make_figures.py)（生成本页所有图）。

## 用 XOR 验证表达能力 {#xor}

<!-- path:step -->

刚才只算了四个中心。现在给每个中心周围撒上一团带高斯噪声的点，对角仍是同一类。经典的感知机局限在这里就能看见：连四个中心都不能靠一条直线分开。

三个模型，同样的数据和训练配置：

| 模型 | 参数量 | 准确率 |
| --- | --- | --- |
| A `Linear(2,1)` | 3 | 50.0% |
| B `Linear(2,8) → Linear(8,1)`，**无激活** | 33 | 50.0% |
| C `Linear(2,8) → ReLU → Linear(8,1)` | 33 | 100% |

![三种决策边界](assets/decision-boundaries.svg)

**B 和 C 是同一个架构、同样 33 个参数，只差一个 ReLU。** B 的两个权重矩阵乘起来是 $(1,8)\times(8,2) = (1,2)$，一行而已，和 A 的形式完全相同——所以它和 3 参数的逻辑回归一样弱。

表里是这次实验的训练准确率。为什么会看到 50%，明明一条直线就能切出一个角？要分清两个目标：

- 对四个等权、完全对称的中心，用逻辑回归最小化交叉熵。把权重和偏置都设为 0，四个概率都是 0.5，正负两类的梯度正好抵消。损失是凸的，所以这里已经取到最小值 $\ln 2\approx0.693$。统一处理平局，只能猜对一半。
- 如果只数猜对了几个，切出一个角就能猜对三个，准确率是 75%。四个中心不可能全对。加了随机噪声后，样本不再严格对称，不能用这两个百分比断言每次训练的结果。

### 隐藏层在几何上做了什么 {#_8}

把输入空间的方格网推过隐藏层，看它被揉成什么样：

![输入空间到隐藏空间的形变](assets/hidden-space.svg)

（画图用的是 2 个隐藏单元的版本，因为二维才画得出来。）ReLU 沿一条折痕把平面对折，两类点落到了同一条直线的两侧——**输出层依然只是逻辑回归**，只是长在了这个新坐标系上。

<!-- widget:xor -->

## 一张表：从线性模型到 Transformer {#transformer}

<!-- path:step -->

| | 特征映射 $\phi$ | 最后一步 | 边界形状 |
| --- | --- | --- | --- |
| 线性回归 | 无 | $\mathbf{w}^\top\mathbf{x}$ | 超平面 |
| 逻辑回归 | 无 | $\sigma(\mathbf{w}^\top\mathbf{x})$ | 超平面 |
| polynomial / kernel | 你自己选 | 线性分类器 | 输入空间里的曲面 |
| MLP | 学出来 | 线性分类器 | 同上，但 $\phi$ 是学的 |
| CNN | 学出来，卷积共享权重，满足平移等变 | 线性分类器 | 同上 |
| Transformer | 学出来，$N$ 层注意力 + FFN | 线性分类器 | 同上 |

## Transformer 的最后一层也是线性分类器 {#transformer_1}

<!-- path:step -->

$$\mathbf{h} = \text{TransformerBlocks}\big(\text{Embed}(\mathbf{x})\big), \qquad \text{logits} = W_{\text{head}}\, \mathbf{h}$$

$$p(\text{token}_i) = \text{softmax}(\text{logits})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

拿点单补全来说，词表里有「拿铁」「美式」等候选。每个候选都对应一个分数。只有两类时，softmax 等价于对两个分数之差做 sigmoid。换成整个词表，配上交叉熵后，对每个分数求导，仍是预测概率减去目标：

$$\frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i$$

<details markdown="1">
<summary>词表里有那么多词，为什么只给正确词减 1？</summary>

把小票上真正出现的词记作 $c$。这次只有一个正确答案，$y_c=1$，其他位置的 $y_i$ 都是 0。把 softmax 代进这一次预测的交叉熵：

$$
\begin{aligned}
\mathcal L&=-\ln p_c\\
          &=-z_c+\ln\sum_j e^{z_j}.
\end{aligned}
$$

改动候选词 $i$ 的分数 $z_i$ 时，右边第二项总会变。用链式法则求导，得到 $e^{z_i}/\sum_j e^{z_j}=p_i$。第一项 $-z_c$ 只在改动正确词的分数时才变，这时导数是 $-1$。两项相加，正确词得到 $p_c-1$，其余词各自得到 $p_i$。

</details>

<!-- path:result -->

假设小票上写的是「拿铁」，模型给它 0.50 的概率，它这一项的梯度就是 $0.50-1=-0.50$。

这正是[一次训练](deep-dives/training-step.md)里会用到的数。最后的 `lm_head` 只负责根据已有特征给词表里的每一项打分，前面的各层则负责把上下文整理成这些特征。

## 模型在逼近什么？ {#function-approximator}

<!-- path:optional -->

广义上是。监督学习模型都在一个参数化的函数族里，寻找一个函数 $f_\theta$，去逼近未知的真实映射 $f^*$，或真实的条件分布 $p^*$：

$$
\theta^*=\arg\min_\theta \frac{1}{N}\sum_{i=1}^{N}\ell\big(f_\theta(x_i),y_i\big).
$$

这里最容易混淆的是：**“整个模型是 approximator”不等于“整个模型是 linear approximator”。**

| 名称 | 形式 | 到底哪里是 linear |
| --- | --- | --- |
| 线性逼近器（linear approximator） | $\hat f(x)=\mathbf{w}^\top\mathbf{x}+b$ | 对输入是仿射变换，对权重和偏置是线性的 |
| 固定 basis 的线性逼近器 | $\hat f(x)=\sum_j w_j\phi_j(x)$ | 对 $w_j$ 线性；对原始输入可以非线性 |
| 神经网络逼近器（neural function approximator） | $f_\theta(x)=W_L\phi(\cdots\phi(W_1x))$ | 最后一层常是 linear readout，但整个映射通常非线性 |
| 语言模型 | $p_\theta(x_t\mid x_{<t})$ | 逼近的是下一个 token 的条件分布（next-token conditional distribution），并非只输出一个固定答案的函数 |

所以 polynomial regression 很有代表性：加入 $x^2$ 后，它对 $x$ 已经不是线性的，但仍然**对参数线性（linear in parameters）**。神经网络再向前一步，连 basis / feature map $\phi$ 也一起从数据中学习。

<details class="interview" markdown="1">
<summary>Universal approximation theorem 到底保证了什么？</summary>

对合适的非线性激活和足够宽的网络，在紧致集合（compact set）$K$ 上，对任意连续目标函数 $f^*$ 和任意 $\varepsilon>0$，都**存在**一组参数使

$$
\sup_{x\in K}\left|f_\theta(x)-f^*(x)\right|<\varepsilon.
$$

它说明网络的函数族有足够强的**表达能力（expressivity）**，但没有保证：

- gradient descent 一定能找到这组参数；
- 有限训练数据足以确定正确函数；
- 所需网络足够小、训练足够便宜；
- 训练分布外（out-of-distribution）仍能正确外推；
- 训练 loss 很低就一定有好的 generalization。

因此 “universal approximator” 是一个**存在性结论（existence result）**，不是“这个模型一定学得好”的质量认证。

</details>

对 Transformer 也一样：最后的 <code>lm_head</code> 是线性的，但

$$
x_{<t}\longmapsto \mathbf{h}_t\longmapsto
\operatorname{softmax}(W_{\text{head}}\mathbf{h}_t)
$$

这条完整映射包含注意力、Softmax、MLP 激活函数和多层组合，整体上用一个高度非线性的函数来逼近条件分布。模型是否有用，还取决于**归纳偏置（inductive bias）、数据、目标函数、优化方法与评估方式**，不能只看表达能力是否足够。

## 能表示，不等于能学到，更不等于能泛化

<!-- path:optional -->

咖啡店的公式在两杯处拐了一次弯。多添几个这样的单元，能把一条曲线描得多准？

用折线逼近 $f(x)=x^2$。区间 $[a,b]$ 上的端点连线是 $s(x)=(a+b)x-ab$，所以

$$s(x)-x^2=(x-a)(b-x)\leq (b-a)^2/4.$$

在 $[0,1]$ 上均匀分成 $M$ 段，最大误差是 $1/(4M^2)$：4 段为 0.015625，10 段为 0.0025。折线也可以写成初始直线加上各拐点的斜率变化：

$$s(x)=b_0+a_0x+\sum_j c_j\operatorname{ReLU}(x-t_j).$$

$t_j$ 是拐点，$c_j$ 是斜率增量。这就给出了一个 ReLU 表示，**但还没证明训练会找到它**。

```python
def square_interpolant(value, segments):
    if type(segments) is not int or segments < 1 or not 0 <= value <= 1:
        raise ValueError("Expected x in [0, 1] and a positive segment count")
    index = min(int(value * segments), segments - 1)
    left, right = index / segments, (index + 1) / segments
    return (left + right) * value - left * right

for segments in (4, 10):
    errors = [
        square_interpolant((index + 0.5) / segments, segments)
        - ((index + 0.5) / segments) ** 2
        for index in range(segments)
    ]
    assert abs(max(errors) - 1 / (4 * segments ** 2)) < 1e-12
```

再看数据够不够：如果只观察 $x=0,1$，$x^2$ 与 $x^2+10x(1-x)$ 在训练点上完全相同，中间却差很多。零训练误差无法判断哪个正确。需要更多数据、合理的先验或约束，而不是只扩大网络。

前面的经验损失最小化是在样本上选参数，不等于已经找到了真实规律。带噪声时，平方损失的总体最优预测在适当条件下是 $\mathbb E[Y\mid X=x]$，也不是逐次猜对所有随机波动。

## 什么时候先试更简单的方法？

<!-- path:optional -->

| 场景 | 值得比较的 baseline | 主要检查 |
| --- | --- | --- |
| 特征少、关系近似线性、数据有限 | 带正则的线性 / logistic regression | 缩放、校准、解释性 |
| 结构化表格，有非线性和交互 | 树与 boosting | 类别、缺失值、跨时间迁移 |
| 有合适的相似性、样本量可控 | Kernel 方法 | 正则、kernel 和计算成本 |
| 文本、图像、需要迁移表示 | 神经网络 / 预训练表示 | 数据量、迁移收益、算力 |

这不是按数据类型选模型的死规则。公平比较要用相同切分、可比的调参预算，以及只在训练集拟合的预处理。时间序列随机打散不能证明未来泛化；同一个人的多条记录可能需要分组切分。结论应是“在这些数据和约束下更合适”，不是“函数族更强就一定赢”。

## 自检 {#_9}

<div class="taste-check">
  <strong>不看上面的表，试着回答：</strong>
  <ol>
    <li>为什么很多层 linear layer 中间没有 activation，最后仍然只是一层 linear？ <span class="qa-given">题设：有 $n$ 个样本，每个样本 $d$ 维。两层的权重矩阵分别是 $d\times h$ 和 $h\times k$，都有偏置。写出合并后的权重和偏置。</span></li>
    <li>sigmoid + cross-entropy 真正改善的是表达能力，还是优化行为？</li>
    <li>“隐藏层学习一个新坐标系”这句话，怎样用 XOR 的图来证明？</li>
    <li>为什么 multi-label 用 Sigmoid，而 mutually exclusive multi-class 用 Softmax？</li>
    <li>为什么 LSTM 的 gate 用 Sigmoid，而 candidate memory 用 Tanh？</li>
    <li>为什么 <code>lm_head</code> 是 linear readout，但整个 Transformer 不是 linear approximator？</li>
    <li>Universal approximation theorem 保证了什么，又没有保证什么？</li>
  </ol>
</div>

## 继续阅读 {#_10}

- [Transformer 架构](transformer.md) —— 那个 $\phi$ 具体长什么样
- [Post-Training](../05-post-training/) —— 训练完之后还怎么改它
- [表征与记忆](../02-memory/) —— $\mathbf{h}$ 里该留下什么

## 快速学习：最后一层是线性的，整个模型呢？ {#linear-readout-learned-feature-map}

<details class="interview" markdown="1">
<summary>一句话主线与参考回答</summary>

**快速记忆**：线性模型在给定特征空间里画超平面；神经网络用非线性层学习新的坐标 $\phi_\theta(x)$，再由线性输出头（linear head）读出结果。

**参考回答**

> 多个线性层没有激活函数时，仍可合并成一个矩阵。加入 ReLU 等非线性后，网络可以学习分段非线性的特征映射，使原空间中的复杂边界在隐藏空间（hidden space）里变得线性可分。最后一层线性不代表整个模型线性。

被追问 universal approximation 时，回到[上面那一节](#function-approximator)：它是存在性结论，不保证找得到、学得好。

</details>

## 参考论文 {#_11}

- [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) — Rumelhart, Hinton & Williams, 1986
- [Multilayer feedforward networks are universal approximators](https://www.sciencedirect.com/science/article/abs/pii/0893608089900208) — Hornik et al., 1989
- [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) — He 初始化与 ReLU
