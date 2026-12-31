# RoPE 与长上下文：能塞进去，就能读懂吗？

**中文** · [English](position-and-context.en.md)

> 最近审阅：2026-10 · 前置：[多头注意力](../core/multi-head-attention.md)

<span id="two-doors" data-language-landmark></span>弄堂里原来只有 8 户人家，门牌挨着排。后来弄堂往里延，一直排到了 128 号。邮递员头一回给 10 号送信，在 8 号门口问路。你说：**「再往里走两家，跟从 3 号走到 5 号一样。」**

![一排石库门照顺序钉着门牌：3 号到 5 号、8 号到 10 号都是过两个门；前 8 家是平常走惯的，9 号到 128 号是新接的，还没走过，中间一封信打着问号](../assets/scene-door-numbers.svg)

两段路的起点、终点都不同，走法却一样：$5-3=2$，$10-8=2$。可要是有封信需要转寄，转寄地址又夹在一大本投递记录里，会数门牌就不够了。

把模型的上下文窗口（context window）从 8K 调到 128K，也有两个问题。模型怎么知道两个词隔了多远？整本投递记录都放得下了，**它能找到那条转寄地址，把信送对吗？**

常见的绝对位置编码给输入加上一个位置向量。旋转位置编码（Rotary Position Embedding，RoPE）换了个做法：算注意力分数前，先把查询向量（query）和键向量（key）各自转一个角度。两个角度都跟门牌号有关，算完点积，为什么只剩下门牌号的差？

## 从二维旋转开始

<!-- path:step -->

<span id="rotation-example" data-language-landmark></span>先看一个平面。把向量想成一根从原点出发的箭头。让它逆时针转 $\phi$，长度不变，新的坐标可以用这个矩阵算出来：

$$
R(\phi)=
\begin{bmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{bmatrix}.
$$

约定每走一格转 $\theta$。位置 $p$ 上的 query 变成 $R(p\theta)q$，位置 $r$ 上的 key 变成 $R(r\theta)k$。

算点积时，左边的旋转矩阵要转置。对旋转来说，转置就是往回转：$R(p\theta)^\top=R(-p\theta)$。先转 $r\theta$ 再往回转 $p\theta$，两个角度一加，就有

$$
(R(p\theta)q)^\top R(r\theta)k
=q^\top R((r-p)\theta)k.
$$

RoPE 用两次旋转的角度差表示相对位置。把 query 和 key 一起往后挪十格，两边就都多转了同样的角度，角度差不变。

回到图里。送信是从 3 号走到 5 号，算因果注意力（causal attention）时，我们站在 **5 号，往回看 3 号**。所以 $r-p=3-5=-2$。站在 10 号看 8 号，$8-10$ 也等于 $-2$。负号只表示往回看。

两次代进去都是 $q^\top R(-2\theta)k$。这里要固定旋转前的 $q,k$；真把一句话挪到另一段里，上下文变了，隐状态（hidden states）也可能变，最后的分数未必相同。

<!-- path:result -->

拿一支朝右的箭头试试。取 $q=k=[1,0]$，每格转四分之一圈，$\theta=\pi/2$。从 1 回看 0，两支箭头互相垂直，点积是 0；从 4 回看 3，仍是 0。

门牌那两组都要回看两格，转角是 $-2\times\pi/2=-\pi$。半圈过后，朝右的箭头变成朝左，$[1,0]\cdot[-1,0]=-1$。

这里特意挑了好算的角度。要是回看六格呢？比两格多转了一整圈，箭头又朝左了。

## 为什么不只用一个频率？

<!-- path:step -->

刚才那对坐标分不清两格和六格。再配一支转得慢些的箭头，快的已经绕了一圈，慢的还没转回来。RoPE 把一个注意力头里参与旋转的维度两两配对，每对用一个频率。常见的写法是

$$
\theta_j=b^{-2j/d},\quad j=0,\ldots,d/2-1.
$$

$d$ 是参与旋转的维数，$b$ 是基数。取 $d=4,b=10000$，第一对每格转 1 弧度，第二对每格只转 $10000^{-1/2}=0.01$ 弧度。隔 10 格，一对转了 10 弧度，另一对才转了 0.1 弧度。它们看的是同一段距离，变化的快慢却不同。

[RoFormer](https://arxiv.org/abs/2104.09864) 给出了这种编码。读实现时，除了核对旋转多少维、频率怎么算、用缓存时位置从哪儿算起，还要看一个容易漏掉的细节：**到底哪两个数配成一对？** 配错了，张量的形状完全看不出来。

### 相邻配对和前后半配对，差在哪？ {#rotary-layout}

一个 head 只有 4 维时，区别很好看清：

| 配对方式 | 第一对 / 第二对 |
| --- | --- |
| 相邻配对（interleaved） | `(x0,x1)` / `(x2,x3)` |
| 前后半配对（split-half） | `(x0,x2)` / `(x1,x3)` |

把相邻布局的 `[x0,x1,x2,x3]` 重排成 `[x0,x2,x1,x3]`，就能用 split-half 实现同样的旋转。**这个重排必须与 Q/K 投影权重一致**，不是只换一个 `rotate` 函数；每个 head 都要按自己的边界重排。

例如 `q=[1,2,3,4]` 在位置 1，`k=[4,3,2,1]` 在位置 0，频率为 `[1,0.01]`。不重排就直接换配对，点积会从约 11.1452 变成 6.8878。两者各自仍满足相对位置恒等式，所以“同样距离得到同样点积”的测试发现不了这类权重错配。

拿 Llama 3 来说，[Meta 的原版实现](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L65-L75) 用相邻配对，而 [Transformers v4.44.2 转换脚本](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/convert_llama_weights_to_hf.py#L148-L150) 会重排 Q/K 权重，以匹配其 split-half 布局。本站的 [`apply_rope`](../code/model.py) 使用后者；直接加载原始权重前，需要先确认是否已经做过转换。

下面这段代码只验算旋转的恒等式，不加因果掩码。把位置从 $(2,5)$ 换成 $(9,12)$，两次都是 $r-p=3$。要检查配对有没有弄错，还得拿同一份权重和原实现逐项比。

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

从 10 号看 8 号，虽然多了两个新门牌，回看两格却是模型在短序列里就见过的情况。**从 128 号看 3 号就不同了。** 回看 125 格，在只有 8 格的序列里一次也碰不到。

这个角度照样算得出来。难的是，训练时学到的那套打分方式，遇到这么大的间隔还管不管用？有的坐标对可能已经转了许多圈，看起来很像近处的某个位置；别的坐标对仍能提供区别。只看一对转没转满一圈，判断不了模型会不会认错。

> 门牌号挨个往上加，不会重复，旋转却会绕回来。还有个差别：邮递员一次找一户，注意力要给所有可见的位置打分，再一起做归一化。窗口从 8K 扩到 128K，跟正确地址长得很像的干扰项也可能多起来。

所以，测长上下文时，光在文末藏一个醒目的关键词还不够。可以把同一条线索移到中间，加几条近似的记录，或者把答题要用的两条线索隔得更远。文末我们会用那封转寄信试一次。

## 插值、改频率、继续训练，各在做什么？

<!-- path:step -->

位置插值（position interpolation）把 $p$ 换成 $p/s$。想扩到 4 倍长，取 $s=4$。图里 8 号和 10 号就落在了 $8/4=2$ 和 $10/4=2.5$，原先两格只剩半格。远处的位置被压回熟悉的范围，代价也很直观：原先紧挨着的两个词现在只差 0.25 格，角度差也缩小了。

| 方法 | 改变什么 | 不能保证什么 |
| --- | --- | --- |
| 不缩放，直接使用更长位置 | 输入范围 | 不保证模型在新距离上稳定 |
| 位置插值 | 把位置压回较短范围 | 不保证短距离关系完全不受影响 |
| 频率相关的缩放，如 YaRN | 不同频段采用不同调整，并配合相应 attention scaling | 不是随便改一个 base 就等价 |
| 长上下文继续训练 | 让模型适应新长度与位置设置 | 要花数据和计算，也需要验证短文本能力 |

[Position Interpolation](https://arxiv.org/abs/2306.15595) 和 [YaRN](https://arxiv.org/abs/2309.00071) 对这个取舍给出了不同的解法。换到自己的模型上，除了测长文，也要看看短句里相邻的词还分不分得清。

## YaRN：哪些频率该缩，哪些先保留？

<!-- path:step -->

把位置除以 4，等价于把所有频率都除以 4。可转得快的那几对坐标，恰好能把相邻位置区分开，值得一起放慢吗？YaRN 让不同频率慢下来的幅度有所区别。同一对坐标在各个 token 上仍然共用一个频率。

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

看表格中间一行：2.5 圈正好在 1 圈和 4 圈的中点，所以 $\gamma=0.5$。代进去，原频率乘上 $0.5/4+0.5=0.625$。实际代码也可能在维度索引上做过渡，还要处理取整，核对原训练长度和检查点配置。这段教学代码不能直接替换模型里的实现。

YaRN 还会调整注意力分数的尺度。把 Q、K 各乘 $a$，点积就乘了 $a^2$。比如分数 `[0,1]` 经过 softmax 得到约 `[0.269,0.731]`，分数翻倍后变成 `[0.119,0.881]`，第二项分到的权重更大了。这里调的是读上下文时各位置的权重，生成时的采样温度（sampling temperature）调的是下一个 token 的概率分布。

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

表里用「query 的局部位置减去 key 的局部位置」表示往回看了几格。注意符号：这里回看一步记作 $+1$，代回开头旋转公式里的 $r-p$ 则是 $-1$。一旦 query 的局部位置被限制在 $c-1$，上一个 chunk 里较远的部分和更早的 chunk 就不再保留完整的距离信息。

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

模型和批大小（batch size）不变，从 8K 到 128K，长度变成 16 倍。普通 KV 缓存每个位置存一份键和值，空间也就大约变成 16 倍。

预填充（prefill）要算多少对注意力分数？在稠密因果注意力里，第一个位置能看 1 个位置，第二个能看 2 个，依次加起来是 $1+2+\cdots+L=L(L+1)/2$。长度变成 16 倍，配对数约为原来的 $16^2=256$ 倍。

这不等于运行时间也要乘 256。前馈网络（FFN）、算子实现（kernel）、并行方式和访存都会影响耗时。

回到那本投递记录。如果只需要查一个地址，先检索再读几条记录，往往能省不少计算。要是答案得靠两条记录才能拼出来，检索漏掉一条，或者摘要省掉一个门牌号，模型再会推理也没用。

## 怎么做一次像样的长文本检查？

<!-- path:step -->

<span id="forwarding-address" data-language-landmark></span>在投递记录里放两句话，一句写在前面，另一句隔了几十页：

1. 「林阿姨从 5 号搬到了 64 号。」
2. 「64 号的信，请交给 10 号代收。」

先问「林阿姨现在住几号？」只看第一条就知道是 **64 号**。再问「给林阿姨的信该交到几号？」这次要答 **10 号**，还得把两条记录都指出来。如果模型还是答 64 号，可以再追问它看没看到代收的那条记录。

固定模型版本、RoPE 配置、分词器（tokenizer）和解码设置。把第一条记录轮流放在开头、中间和结尾，再插入几条其他住户的搬家记录。每次只改一项，看看是哪一次开始答错的。

除了答对多少、引用能不能支持答案，也记下首个 token 延迟（TTFT）、峰值显存，以及短文本上的表现有没有退步。再对齐开关缓存前后的 logits，误差应在容差内。遇到不一致，重点查填充（padding）、位置偏移和一次解码多个 token 时的掩码。

这样就能分开看三件事：整本记录能不能放进去，地址隔得远了还能不能找回来，找到了又能不能把信送对。

如果接着好奇“那为什么有些模型不加 RoPE？”，读 [NoPE 与顺序信息](nope-and-order.md)。从一个换序算例开始，再看 causal mask、循环状态和 Kimi K3 的混合设计。
