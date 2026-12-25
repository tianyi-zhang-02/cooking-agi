# 双塔检索（dual encoder）：为什么把查询和文档分开算？

**中文** · [English](dual-encoder.en.md)

> 最近审阅：2026-10

搜 `attention mask shape mismatch`，笔记 D 给的办法是 `align dimensions before padding`，先对齐维度再填充。四个词一个也没对上，[关键词检索给了它 0 分](tfidf-and-bm25.md#mask-keywords)。怎样才能让 D 也出现在搜索结果里？

让模型把报错和每段笔记放在一起读，或许能看出两者的关系。可库里有一百万段，每换一个问题就得再读一百万对。笔记没变，能不能只读一遍？

**双塔检索**把两次阅读分开。笔记入库时，先给每段算一个向量。只要原文和编码方式没变，这些向量就能反复用。问题来了，只需编码一次问题，再去找相近的文档向量。

只需要知道向量点积，就可以跟完下面的例子。想动手的话，跳到[手算一次训练](#training-step)；已经用过向量库，可以直接看[索引和模型为什么会对不上](#index-version)。数字都是教学用的。

## 分开编码，换来什么？ {#1}

<!-- path:step -->

查询编码器把问题变成向量 $\mathbf q=f_\theta(x)$，文档编码器把段落变成 $\mathbf d=g_\phi(y)$。两边可以共享参数，也可以使用不同参数；“双塔”描述计算路径，不一定是两套完全不同的模型。

$$
s(x,y)=\mathbf q^\top\mathbf d.
$$

如果先把两个向量都除以各自的长度，点积就是余弦相似度。归一化之后，方向决定分数；不归一化时，向量的长度也会影响排名。这不是一个可以随便切换的服务端选项，要和训练约定一致。

<span id="mask-vectors"></span>

给这条报错一个单位向量 $(1,0)$，给四篇笔记也各选一个单位向量。先算 D：$1\times0.6+0\times0.8=0.6$。查询的第二个坐标是 0，所以每篇笔记的第一个坐标就是它的得分：

- **B · 当前修复**：$(1,0)$ → 1.0
- **C · 模型总览**：$(0.8,0.6)$ → 0.8
- **D · 另一种解法**：$(0.6,0.8)$ → 0.6
- **A · 旧报错**：$(0,1)$ → 0.0

取前三篇，D 挤掉了旧记录 A。只把名额从三个减到两个呢？留下的是 B 和 C。C 泛讲 Transformer，没给修复办法，却比 D 高了 $0.8-0.6=0.2$ 分。这里四个点积全算过了，D 落选跟索引漏查无关。

两份名单怎么合，见[混合检索的两个名额](hybrid-and-reranking.md#mask-shortlist)。刚才算的四个点积，都在第二行的「近邻搜索」这一步：

```text
文档更新时：文档 → 分段 → 文档编码器 → 向量索引
用户提问时：问题 → 查询编码器 → 近邻搜索 → 少量候选 → 重排
```

文档不用重新编码，点积仍要算。全扫 $N$ 个 $d$ 维向量要做 $O(Nd)$ 次乘加。近似最近邻搜索（ANN）借助索引加快查找，代价是可能漏掉一些精确近邻。延迟、内存和召回率得实测，不能把搜索开销一概写成 $O(\log N)$。

| 做法 | 可以提前算什么 | 每次请求还要算什么 | 损失或代价 |
| --- | --- | --- | --- |
| 双塔 | 文档向量 | 查询向量、近邻搜索 | 编码问题时看不到文档细节 |
| Cross-encoder | 通常不能缓存完整的配对分数 | 查询与每个候选联合编码 | 细粒度比较更贵，通常只用于较小候选集 |
| Late interaction | 文档的多个 token 向量 | 查询 token 与候选 token 的匹配 | 保留更多细节，但索引更大，匹配也更复杂 |

[DPR](https://arxiv.org/abs/2004.04906) 是学习式双编码器的经典例子。[ColBERT](https://arxiv.org/abs/2004.12832) 则展示了 late interaction：不是先把整段文档压成一个点，再做一次点积。

## “相似”是怎么学出来的？ {#2}

<!-- path:step -->

把语言模型输出的向量做平均池化，未必就能让 D 排到 C 前面。怎么教模型区分「能解决问题」和「提到了同一个话题」？这条报错有 B、D 两种解法，我们先从只有一个正例的情况算起。

比如搜「为什么梯度会消失」，有三段笔记，分别讲 RNN 里的一连串乘法、怎样设置学习率、怎样保存 checkpoint。第一段能回答问题，叫**正例**，另外两段用来对照。要让第一段胜出，可以用单正例的对比损失：

$$
\begin{aligned}
Z&=\exp(s^+/\tau)\\
&\quad+\sum_{j=1}^{B-1}\exp(s_j^-/\tau),\\
L&=-\log\frac{\exp(s^+/\tau)}{Z}.
\end{aligned}
$$

$s^+$ 是正例分数，$s_j^-$ 是第 $j$ 个对照的分数，$\tau>0$ 是温度。这里的 $B$ 表示候选总数，本例 $B=3$，即 1 个正例加 $B-1=2$ 个对照。分母 $Z$ 只加这三项，不用遍历全库。正例占的份额越大，损失就越小。

### 有正负例，不等于在做逐对二分类 {#infonce-and-ce}

假设三段都得 0 分。每项取指数都是 1，RNN 那段占 $1/(1+1+1)=1/3$。要是拿它单独跟问题配成一对，用 sigmoid 判断「相关吗」，同一个 0 分却会得到 $1/2$。为什么？

单正例 InfoNCE 问「三段里选哪一段」。从 0 开始编号，这次应选第 0 段。它算的是候选编号上的多类交叉熵（CE），换一批候选，编号 0 就可能指另一篇文档。逐对二分类则独立判断三次：

| 分数都为 0 | 输出 | 监督 |
| --- | --- | --- |
| 候选 softmax | `[1/3, 1/3, 1/3]`，相加为 1 | 正例索引 `0` |
| 每对独立 sigmoid | `[1/2, 1/2, 1/2]`，不要求相加为 1 | 二值标签 `[1, 0, 0]` |

前者的损失是 $-\log(1/3)=\log 3\approx1.099$。后者的二元交叉熵（BCE）按三对取平均是 $\log 2\approx0.693$，求和则是 $3\log 2$。两者问的问题和归一化方式不同，不能按数值大小选目标。公式可对照 [InfoNCE 原论文](https://arxiv.org/abs/1807.03748)和 PyTorch 2.8 的 [CrossEntropyLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html)、[BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html)。

现在添一段同样得 0 分的笔记，原来的分数都不动。Softmax 的分母从 3 变成 4，正例的概率就从 $1/3$ 降到 $1/4$。独立 sigmoid 给原来每一对的概率仍是 $1/2$。

候选 softmax 的概率取决于这次跟谁比，不能把它当成用户喜欢某篇文档的绝对概率。
{: .keypoint }

调用 `CrossEntropyLoss` 时直接传入温度缩放后的 logits。先算出概率再当作 logits 传进去，相当于多做一次 softmax，改变了训练目标。

### 交叉熵并不要求人工标注 {#where-labels-come-from}

损失函数只看到目标和预测，不知道目标是人写的、文本里自带的，还是从配对关系构造的。

| 任务 | 这次在什么范围里选？ | 目标从哪里来？ |
| --- | --- | --- |
| 主题分类 | 预先定义的主题类别 | 人工或其他标注流程 |
| 下一个 token 预测 | 模型词表 | 原文的下一个 token |
| 单正例检索 | 本次采样的候选文档 | 标注、配对数据或其他监督规则 |

它们都可以写成交叉熵。自监督不等于没有目标；InfoNCE 也需要规定哪一对算正例。候选采样决定比较范围，CE 负责在这个范围内计算 loss。词表很大，不意味着语言模型必须改用 InfoNCE；计算代价还取决于输出层、采样与实现，而不是损失的名字。[交叉熵的逐步计算](../00-foundations/pytorch/cross-entropy.md)里可以继续看这些关系。

## 手算一次训练 {#training-step}

<!-- path:step -->

回到那三段笔记。代码把正例放在下标 0，所以 $[s^+,s_1^-,s_2^-]$ 按顺序就是 RNN、学习率和 checkpoint 的分数。这次取 $[2,1,0]$，温度为 1。这里用一般的打分，不限于开头的单位向量点积。

<!-- path:result -->

分母 $Z=e^2+e+1\approx11.107$。RNN 那段占 $p_0=e^2/Z\approx0.665$，三段的 softmax 概率约为 $[0.665,0.245,0.090]$。正例已经排第一，损失却还不是 0：$-\log p_0\approx0.408$。

还会往哪个方向调？记温度缩放后的分数为 $z_j=s_j/\tau$，$p_j$ 为对应的概率。用概率减去目标，式中的 $+$ 就是正例的下标 0：

$$
\frac{\partial L}{\partial z_j}=p_j-\mathbb 1[j=+].
$$

第一项减 1，其余减 0，得到的梯度约为 $[-0.335,0.245,0.090]$。把分数当作独立变量，沿负梯度走一步，RNN 的分数会上升，学习率那段会比 checkpoint 那段降得多。实际训练时，几个分数共用编码器参数，不能保证一步就都按这个方向变。对原始分数 $s_j$ 求导还要乘 $1/\tau$。

<!-- widget:step-contrastive -->

```python
import math

def contrastive_step(scores, temperature=1.0):
    if not scores or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Need scores and a finite positive temperature")
    scaled = [score / temperature for score in scores]
    if not all(math.isfinite(value) for value in scaled):
        raise ValueError("Scaled scores must be finite")
    maximum = max(scaled)
    shifted = [value - maximum for value in scaled]
    weights = [math.exp(value) for value in shifted]
    total = sum(weights)
    probabilities = [weight / total for weight in weights]
    loss = math.log(total) - shifted[0]
    gradients = [(probability - int(index == 0)) / temperature
                 for index, probability in enumerate(probabilities)]
    return loss, probabilities, gradients

loss, probabilities, gradients = contrastive_step([2, 1, 0])
assert abs(loss - 0.407606) < 1e-5
assert gradients[0] < 0 < gradients[1]
assert abs(sum(gradients)) < 1e-12
assert math.isclose(contrastive_step([1e20, 1e20])[0], math.log(2))
```

最后一个检查故意给两个候选相同的巨大分数。它们各占一半概率，loss 应该是 $\log 2$，不是 0。先把所有分数减去最大值，再直接用平移后的数算 loss；不要把大数加回去又减掉，让小的 loss 被浮点舍入吞掉。

如果第二段换成另一篇也能解释梯度消失的文章，分数仍是 1，标签却没改呢？代码照样算出 $+0.245$，仍然要求压低一个正确答案的分数。这就是**假负例**。

### 正例靠近就够了吗？ {#contrastive-geometry}

把所有查询和文档都编码成同一个向量，正例确实“靠得很近”，但任何文档都一样近，检索就失去了区分能力。沿用一个正例、两个对照，取单位向量和温度 1：

<figure class="worked-update" lang="zh-CN" id="geometry-example">
<figcaption>同样让正例重合，还要看其他候选在哪里</figcaption>
<ol>
<li><strong>全挤在一个点</strong><span>query、正例和两个对照都是 (1, 0)。分数为 [1, 1, 1]，正例概率只有 1/3。</span></li>
<li><strong>分开对照文档</strong><span>query 与正例仍是 (1, 0)，两个对照改成 (0, 1)、(−1, 0)。分数变为 [1, 0, −1]。</span></li>
<li><strong>比较结果</strong><span>loss 从约 1.099 降至 0.408。这个例子说明区分候选的作用，不是在证明真实检索效果。</span></li>
</ol>
</figure>

为什么又是 0.408？$[1,0,-1]$ 就是刚才的 $[2,1,0]$ 每项减 1。分子、分母都乘了 $e^{-1}$，概率没变。

看这张图可以问两件事：查询和正例离得近吗（对齐，alignment）？所有向量是不是都挤在一小块地方（均匀性，uniformity）？这里只移动了两个对照，不能证明「均匀就好」。即使文档在圆周上排得很整齐，把每个查询指向错误文档，检索还是会错。

<details markdown="1">
<summary>再深一点：uniformity 的结论有哪些前提？</summary>

[Wang 与 Isola（ICML 2020）§4](https://proceedings.mlr.press/v119/wang20k/wang20k.pdf)分析的是单位球面上的表示、指定的正对与负样本分布。其主要分解讨论固定温度、负样本数趋于无穷的极限；不能直接改写成“训练一个有限 batch 后，向量一定均匀”。论文也指出完美 alignment 与 uniformity 未必能同时实现。

实践中可以看正对距离和表示是否过度集中，但这些只是诊断。正例定义有偏、负例采样不合适时，空间再整齐也不代表满足任务。uniformity 更不是要求每个主题恰好有相同数量的文档。

</details>

## 多个正例和困难负例，怎么处理？ {#4}

<!-- path:optional -->

回到开头的报错。假设只标了 B 能修好它，D 恰好是同一批里另一条问题的正例。把别人的正例拿来当自己的对照，几乎不用多算向量，这就是**批内负例**。可 D 也能修好这条报错。

只拿前三篇 B、C、D 来训练，分数仍是 $[1,0.8,0.6]$，温度为 1。D 的概率是 $e^{0.6}/(e^1+e^{0.8}+e^{0.6})\approx0.269$。只认 B，D 的梯度就是 $0.269-0$。这样，C 和 D 都会收到压低分数的信号。批次越大，遇到假负例的机会也可能越大，要先查重复文档和已知的多份正确答案。

随机抽来的文档、别的用户点过的内容、没被曝光的内容，都不自动等于当前查询下已确认不相关。它们可能是训练用的对照，但这个假设要写清楚，不能把“没有正标签”说成“用户拒绝过”。

如果已知正例集合 $P$，一种设计是最大化它们的总概率：

$$
L_{\mathrm{set}}=-\log\sum_{j\in P}p_j.
$$

取 $P=\{B,D\}$。只要 B 和 D 的概率之和不变，哪怕几乎全给了 B，这个损失也不变。只需找到任意一种修法时，这样做有道理。

如果希望两种解法都搜得到，可以把各自的损失取平均：$L_{\mathrm{avg}}=-|P|^{-1}\sum_{j\in P}\log p_j$。这相当于给 B、D 各分一半目标概率。分数没动，D 的梯度却变成 $0.269-0.5=-0.231$。现在训练目标要求压低 C、抬高 D。

困难负例（hard negative）也不是越难越好。一个排得很靠前的“负例”，可能是模型分不清，也可能是标签漏了。可以检查一小批高分错误，再决定要不要增加难度。无论如何，都要记录负例从哪里来、何时挖掘、用的哪个模型；相关背景见[反馈与训练目标](../01-data-and-feedback/feedback-to-objectives.md)。

评估也要固定候选池与标注口径。增加负例数量或改变采样方法，会改变任务难度；此时 loss 或 Recall 的变化，不能全部归因于模型变好或变坏。

## 模型升级了，为什么反而搜不到？ {#index-version}

<!-- path:optional -->

假设训练更新了两个编码器，却只上线新的查询编码器，索引里还是旧文档向量。维度都一样，API 也正常，但两个空间未必还对齐。除非训练明确约束兼容旧空间，否则“同样是 768 维”不代表可以混用。二维旋转的算例，以及索引旁该存哪些版本信息，见[换模型为什么要重建索引](embedding-models.md#index-swap)。

上线前，拿几条原来搜得对的问题回放一遍，核对两端的模型版本、文本模板和归一化方式。若文档要重新编码，新查询模型就和新索引一起切换，旧的一对留着回滚。还有问题时，用同一条查询、同一批文档，分别跑精确搜索和近似搜索：

1. **精确搜索也找不到**：先查表示、训练数据、分段和文档是否入库。
2. **精确搜索能找到，ANN 找不到**：再查索引参数、量化、过滤和检索预算。

第 2 步用的“ANN 召回率”只衡量近似搜索相对精确近邻丢了多少，和“相关文档 Recall”不是一回事，区别见[向量索引](vector-indexes.md#ann-vs-task-recall)。

## 单向量不够时，先别急着堆塔 {#6}

<!-- path:optional -->

一条查询同时包含“适合初学者”和“包含数学推导”，一个向量可能丢掉其中的限制。可以先试关键词补充、改写查询或小候选集重排，再考虑多向量。多向量值得做的证据，是它找到了单向量漏掉的有用文档，而不只是用了更多查询预算。

比较时固定最后交给重排的候选数量，记录新增相关文档、重复比例、延迟和索引大小。准备挑具体模型，可以读 [Qwen3 Embedding 与 BGE-M3](embedding-models.md)；要组合几路结果，再看[混合检索与重排](hybrid-and-reranking.md)。
