# RoPE 与长上下文：能塞进去，就能读懂吗？

**中文** · [English](position-and-context.en.md)

> 最近审阅：2026-10 · 前置：[多头注意力](../core/multi-head-attention.md)

弄堂里的门牌照顺序一家家往里钉。3 号过两个门是 5 号，8 号过两个门是 10 号，隔几个门，看号头（门牌号）一减就晓得（知道）。从前这条弄堂只有 8 家，邮递员走得熟透；今年往里接了一大段，门牌一直钉到 128 号。**门牌钉好了，邮递员就认得路了吗？**

![一排石库门照顺序钉着门牌：3 号到 5 号、8 号到 10 号都是过两个门；前 8 家是平常走惯的，9 号到 128 号是新接的，还没走过，中间一封信打着问号](../assets/scene-door-numbers.svg)

不一定。算隔几个门，新的一段跟老的一段一样算；可后面那一百多家，邮递员一趟也没走过。寄到弄堂当中的信送不送得到，要真的去送一趟才晓得。

长上下文也是这样。把配置里的 context length 从 8K 改成 128K，模型不报错，只能说明程序容纳了这些位置。**它有没有学过这么远的关系，能不能找回中间的证据，还要另测。**

常见的绝对位置编码把位置向量加到输入上。RoPE 则在算注意力分数前，按各自的位置旋转查询和键。假设内容向量不变，从第 3、5 个位置一起移到第 8、10 个位置，两次都相隔 2 步，旋转后点积里的位置因子也就相同。

## 从二维旋转开始

<!-- path:step -->

对二维向量，旋转矩阵为：

$$
R(\phi)=
\begin{bmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{bmatrix}.
$$

位置 $p$ 的 query 变为 $R(p\theta)q$，位置 $r$ 的 key 变为 $R(r\theta)k$。于是

$$
(R(p\theta)q)^\top R(r\theta)k
=q^\top R((r-p)\theta)k.
$$

RoPE 用两次旋转的角度差表示相对位置。把两个位置一起往后移十格，两个角度增加同样多，差值不变，所以固定 $q,k$ 的点积也不变。实际模型的隐状态（hidden states）还取决于上下文，不能因此说整个模型对平移不敏感。

<!-- path:result -->

用 $\theta=\pi/2$ 做示意，取 $q=k=[1,0]$。位置 0 与 1 的点积为 0；换成位置 3 与 4，仍为 0。距离变成 2 时点积为 -1。

旋转没有改变各自长度，只改变了方向关系。这不是实际模型的频率配置。

## 为什么不只用一个频率？

<!-- path:step -->

把 head 的维度拆成多个二维对，每对使用一个频率。常见基础写法是

$$
\theta_j=b^{-2j/d},\quad j=0,\ldots,d/2-1.
$$

$d$ 是这里旋转的维度，$b$ 是基数。假设 $d=4,b=10000$，两对的频率是 1 和 0.01；相隔 10 个位置时，旋转角差分别是 10 和 0.1 弧度。不同频率让模型能利用不同尺度的位置变化。

[RoFormer](https://arxiv.org/abs/2104.09864)给出了旋转式位置编码。实现时还要确认二维配对方式、是否只旋转部分维度、频率约定以及 cache 中的位置偏移。配对顺序与 checkpoint 不一致，shape 一样也会算错。

### 相邻配对和前后半配对，差在哪？ {#rotary-layout}

一个 head 只有 4 维时，区别很好看清：

| 配对方式 | 第一对 / 第二对 |
| --- | --- |
| 相邻配对（interleaved） | `(x0,x1)` / `(x2,x3)` |
| 前后半配对（split-half） | `(x0,x2)` / `(x1,x3)` |

把相邻布局的 `[x0,x1,x2,x3]` 重排成 `[x0,x2,x1,x3]`，就能用 split-half 实现同样的旋转。**这个重排必须与 Q/K 投影权重一致**，不是只换一个 `rotate` 函数；每个 head 都要按自己的边界重排。

例如 `q=[1,2,3,4]` 在位置 1，`k=[4,3,2,1]` 在位置 0，频率为 `[1,0.01]`。不重排就直接换配对，点积会从约 11.1452 变成 6.8878。两者各自仍满足相对位置恒等式，所以“同样距离得到同样点积”的测试发现不了这类权重错配。

这里尤其不能只说“Llama 用哪一种”：固定版本的 [Meta Llama 3 实现](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L65-L75)用相邻配对，而 [Transformers v4.44.2 转换脚本](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/convert_llama_weights_to_hf.py#L148-L150)会重排 Q/K 权重，以匹配其 split-half 布局。本站的 [`apply_rope`](../code/model.py) 使用后者；它不是不经转换就能加载原始权重的承诺。

```python
import math

def rotate_pair(vector, angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return [cosine * vector[0] - sine * vector[1],
            sine * vector[0] + cosine * vector[1]]

def dot(left, right):
    return sum(first * second for first, second in zip(left, right))

query, key = [1.0, 2.0], [3.0, -1.0]
frequency = 0.2
original = dot(rotate_pair(query, 2 * frequency), rotate_pair(key, 5 * frequency))
shifted = dot(rotate_pair(query, 9 * frequency), rotate_pair(key, 12 * frequency))
relative = dot(query, rotate_pair(key, 3 * frequency))
assert math.isclose(original, shifted, abs_tol=1e-12)
assert math.isclose(original, relative, abs_tol=1e-12)
```

## 外推为什么可能出问题？

<!-- path:step -->

训练时只见过短距离，并不保证所有频率在更远距离上都好用。旋转是周期性的，不同距离可能在一些维度上接近；多个频率和学习到的表示共同决定能否区分。

因此不能简单说“RoPE 只依赖相对位置，所以任意长度都成立”，也不能反过来说“某个频率转满一圈就彻底失效”。公式能计算，与训练分布下学到的行为能否推广，是两件事。

> 弄堂的类比管的就是这两件事。门牌号对应位置，3 号到 5 号、8 号到 10 号都差 2，对应旋转角只看 $r-p$；从 8 家接到 128 家，对应 context length 从 8K 改成 128K；平常走惯的那一段，对应训练时见过的长度。类比没讲的有两点：门牌号越往里越大，不会重样，旋转却会转回来，不同的距离在某些维度上可能差不多；邮递员一次只去一家，attention 却是给所有看得见的位置一起打分，位置多了，干扰也跟着多。

检查长上下文时，除了长度，还要变证据位置、干扰内容和所需信息的跨度。只在最后放一个明显关键词，通常不足以证明模型会整合整篇文档。

## 插值、改频率、继续训练，各在做什么？

<!-- path:step -->

简单位置插值把位置 $p$ 换成 $p/s$，例如希望长度扩成 4 倍时使用 $s=4$。原本相邻的两个位置，现在只差 0.25。这样远处位置不会超出训练时见过的范围，同时也减小了相邻位置对应的旋转角差。

| 方法 | 改变什么 | 不能保证什么 |
| --- | --- | --- |
| 不缩放，直接使用更长位置 | 输入范围 | 不保证模型在新距离上稳定 |
| 位置插值 | 把位置压回较短范围 | 不保证短距离关系完全不受影响 |
| 频率相关的缩放，如 YaRN | 不同频段采用不同调整，并配合相应 attention scaling | 不是随便改一个 base 就等价 |
| 长上下文继续训练 | 让模型适应新长度与位置设置 | 要花数据和计算，也需要验证短文本能力 |

[Position Interpolation](https://arxiv.org/abs/2306.15595)与[YaRN](https://arxiv.org/abs/2309.00071)提供了具体方案。这里比较的是设计目的，不复用论文的提升数字作为我们模型的承诺。

## YaRN：哪些频率该缩，哪些先保留？

<!-- path:step -->

想把上下文扩成 4 倍，最直接是所有频率都除以 4。但高频分量本来就能区分相邻位置，一起缩小也会改变这些局部关系。YaRN 的分段处理让不同频率承担不同调整，而不是给每个 token 学一套新频率。

一个直观参照是：这对维度在原训练长度 $L$ 内转了多少圈？

$$
r_j=\frac{L\theta_j}{2\pi},\qquad
\theta'_j=\left(\frac{1-\gamma_j}{s}+\gamma_j\right)\theta_j.
$$

$s$ 是长度扩展倍数；$\gamma_j$ 是随 $r_j$ 从 0 过渡到 1 的权重。低频端更多采用插值，高频端更多保留原频率，中间平滑过渡。**高低频说的是向量的不同二维分量，不是文本靠前或靠后的位置**：同一个 token 同时有这些分量。

用一组方便算的阈值演示：$s=4$，在 1 圈以下取 $\gamma=0$，4 圈以上取 1，中间线性变化。这是教学配置，不是某个 checkpoint 的参数。

| 原训练窗口内的圈数 $r$ | $\gamma$ | 新频率 / 原频率 | 直观变化 |
| --- | --- | --- | --- |
| 0.5 | 0 | 0.25 | 用插值，转得更慢 |
| 2.5 | 0.5 | 0.625 | 两端折中 |
| 8 | 1 | 1 | 保留原频率 |

```python
def yarn_frequency_multiplier(rotations, scale=4.0, low=1.0, high=4.0):
    if rotations < 0 or scale < 1 or not 0 <= low < high:
        raise ValueError("Invalid scaling configuration")
    blend = min(1.0, max(0.0, (rotations - low) / (high - low)))
    return (1 - blend) / scale + blend

assert yarn_frequency_multiplier(0.5) == 0.25
assert yarn_frequency_multiplier(2.5) == 0.625
assert yarn_frequency_multiplier(8.0) == 1.0
assert yarn_frequency_multiplier(2.5, scale=1.0) == 1.0
```

这只是频率分段的数学示意。实际实现还可能把过渡写在维度索引上，涉及取整、原训练长度和 checkpoint 配置，不能直接拿这段函数替换模型代码。

YaRN 还调整 attention 的尺度。若两边 Q、K 都乘 $a$，点积就乘 $a^2$；对同一组分数，这会改变 softmax 的尖锐程度。比如分数 `[0,1]` 的概率约为 `[0.269,0.731]`，乘 2 后约为 `[0.119,0.881]`。这和生成时调 token sampling temperature 不是同一个位置的操作。

因此迁移长上下文配置时，要一起检查频率、attention scaling、训练长度和缓存行为。只看到模型里有个 `rope_theta`，并不等于其他改动都可以省略。

### Attention scaling 和 cache 的两个实现细节

[YaRN 原论文 §3.4](https://arxiv.org/html/2309.00071v2#S3.SS4)在 Llama 系列的实验中采用 $a=1+0.1\ln s$，将 Q、K 的幅度各乘 $a$，对应 logits 乘 $a^2$。$s=4$ 时约为 1.2965 倍，$s=1$ 时回到 1；这是一组经验设置，不是所有新模型都必须用的常数。

推导很短：$(aQ)(aK)^\top=a^2QK^\top$。如果只对部分 rotary 维度乘 $a$，就不能再把**整个点积**写成乘 $a^2$。例如 $Q=K=[2,3]$，原点积 13；两维都乘 2 得到 52，只把第二维乘 2 得到 40。迁移到 partial RoPE / MLA 时必须检查缩放放在哪里。

[作者的固定版本实现](https://github.com/jquesnelle/yarn/blob/995db5b575e75230b3384d658f8b944c9662f775/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py)把过渡区落实到维度索引和取整边界。论文的连续说明、教学函数和某个 checkpoint 的实现，不应不加核对地互换。

### 生成到一半改频率，旧 cache 还能用吗？ {#dynamic-rope-cache}

历史 key 按旧频率旋转，新 query 按新频率旋转，两者的位置规则就不一致了。把历史 key 逆旋转再按新规则旋转，能修正这一层的相位，**却不等于把整段前缀按新频率重新算了一遍**。

原因在下一层：改了第一层的 attention，旧 token 的 hidden state 也可能改变。第二层的 K 和 V 都从这些 hidden states 投影而来；只重转 K 的角度，不会更新它们的内容，更不会重算 V。

用一个简化的加权和看这件事：第一层读两个 value `[0,10]`，权重 `[0.2,0.8]` 得到 8；新频率若让权重变成 `[0.5,0.5]`，结果就是 5。即使第二层的 value 投影只是恒等映射，缓存也应该从 8 变成 5。这个示意略去了残差、Norm 和 FFN，只说明为什么“V 没有旋转”不代表 V 与前面各层的 RoPE 无关。

| 做法 | 能保证什么 | 代价或限制 |
| --- | --- | --- |
| 一个请求内固定频率规则 | K/Q 与逐层状态来自同一规则 | 需要在请求开始时确定规则 |
| 更改后重新 prefill 整段前缀 | 所有层的 K/V 都重新计算 | 多花一次前缀计算 |
| 只重新旋转旧 K | 修正 K 的旋转相位 | 深层 K/V 内容仍旧；一般只是近似 |

用完整 prefill 作对照时，要让它从一开始就采用同一套新规则，再比较跨越 scale 变化边界的 decode。若实现采用近似，误差应该单独测，而不是因 shape 相同就认定缓存正确。还要固定权重、关闭 dropout，并允许相应 dtype 的舍入误差。

## DCA：跨过 chunk 边界，距离怎么算？

<!-- path:optional -->

[Dual Chunk Attention](https://arxiv.org/abs/2402.17463) 不直接把所有位置按相同比例压缩，而是区分同 chunk、前一个 chunk 和更远的 chunk。下面讲的是该论文的位置处理，不代表所有 2026 长上下文模型都采用它。

设原窗口长度为 $c$，chunk 长度为 $s<c$，query 在位置 $i$、key 在 $j\le i$。key 使用 $j\bmod s$；query 的位置随两者关系变化：

| 关系 | query 的局部位置 | 想保留什么 |
| --- | --- | --- |
| 同一个 chunk | $i\bmod s$ | chunk 内的相对距离 |
| 前一个 chunk | $\min(s+i\bmod s,c-1)$ | 边界附近的连续关系 |
| 更早的 chunk | $c-1$ | 避免很大的、未训练过的位置差 |

最终 RoPE 距离是该 query 位置减去 key 局部位置。被截断到 $c-1$ 的位置（前一个 chunk 里较远的部分，以及更早的 chunk）会失去远距离的精细区分；DCA 并没有恢复无限精确的位置。

取 $c=8,s=5$。位置 5 看位置 4，本来相隔 1；如果两边直接取模，会变成 $0-4=-4$。相邻 chunk 的处理给出 $5-4=1$。再往后，位置 8 看位置 4，得到 $7-4=3$，不再等于真实距离 4：这是限制位置范围的代价。

```python
def dca_distance(query_position, key_position, window=8, chunk=5):
    values = (query_position, key_position, window, chunk)
    if any(type(value) is not int for value in values):
        raise ValueError("Expected integer positions and sizes")
    if not 0 <= key_position <= query_position or not 0 < chunk < window:
        raise ValueError("Expected causal positions and chunk < window")
    gap = query_position // chunk - key_position // chunk
    if gap == 0:
        query_local = query_position % chunk
    elif gap == 1:
        query_local = min(chunk + query_position % chunk, window - 1)
    else:
        query_local = window - 1
    return query_local - key_position % chunk

assert dca_distance(4, 3) == 1
assert dca_distance(5, 4) == 1
assert dca_distance(6, 4) == 2
assert dca_distance(8, 4) == 3
assert dca_distance(10, 0) == 7
```

这是单个 query–key 对的位置算例，不是 DCA kernel。完整实现还要对不同区域的结果做**全局归一化**，不能平均各 chunk 已归一化的 attention 输出。[分批合并的算例](attention-residuals.md#batched-merge)算了平均为什么会错（正确是 3，平均得 2）；合并时要保留每块的最大值和指数和，做法与 [online softmax](attention-kernels.md#online-output) 相同。

DCA 不等于只看几个 chunk：它仍可读取全部历史，也没有自动消除 dense attention 的二次计算。验证时除长文任务，还应专门移动证据跨越 chunk 边界，检查边界、padding、cached / uncached logits。不用额外训练就能运行，不等于换到任何 checkpoint 都不掉质量。[作者实现](https://github.com/HKUNLP/ChunkLlama) 提供了具体接法。

## 位置问题解决后，还要付哪些成本？

<!-- path:step -->

<!-- path:result -->

固定模型与 batch，从 8K 到 128K，长度是 16 倍：普通 KV 存储约为 16 倍，dense prefill 的 attention 配对数约为 256 倍。

整体运行时间不必正好是这个倍数，因为 FFN、kernel、并行与内存访问也参与其中。

“能访问长文”还不等于“必须一次塞进全部长文”。检索后读证据更省，但可能漏掉需要联合理解的信息；摘要更短，但可能丢细节。选择取决于任务，不是 context window 越大就一定越好。

## 怎么做一次像样的长文本检查？

<!-- path:step -->

固定模型版本、RoPE 配置、tokenizer 与解码设置。把同一关键证据放到开头、中间、结尾，增加相似干扰项；再加入必须联合两处证据才能回答的问题，不能只做单点查找。

同时报告准确率、引用是否真支持答案、TTFT、峰值显存和短文本回归。cache 开关前后的 logits 也要在容差内对齐，尤其检查 padding、位置偏移和多 token decode 的 mask。

这些检查能帮助区分：增加的是输入容量、可用的检索距离，还是跨长文的任务能力。

如果接着好奇“那为什么有些模型不加 RoPE？”，读 [NoPE 与顺序信息](nope-and-order.md)。从一个换序算例开始，再看 causal mask、循环状态和 Kimi K3 的混合设计。
