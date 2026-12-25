# BLIP 到 InstructBLIP：怎样把视觉信息交给语言模型？

**中文** · [English](blip-and-q-former.en.md)

> 阅读时间：约 14 分钟 · 最近审阅：2026-10

假设一张照片里有自行车、骑车的人，还有一块限速牌。找出与它匹配的描述、判断“人在推车”是否正确、回答“限速多少”，需要用到的信息并不完全一样。**所以训练目标、连接模块压缩掉什么、问题要不要参与提取视觉特征，都要按任务分开选。**

[CLIP](clip.md) 先教我们比较图文向量。这一篇往前走：先看 BLIP 怎样分别训练配对、匹配和生成，再看 BLIP-2 怎样连接现成模型，最后看 InstructBLIP 为什么让问题提前参与视觉特征提取。讲这条路线是为了理解连接模块怎么选，并不推荐在新项目里用这些旧型号。

## BLIP：三个目标不是换名字算同一个分数

<!-- path:step -->

BLIP 使用 MED（multimodal mixture of encoder-decoder，多模态编码器—解码器混合）结构，同一套模型可以切换成单模态编码器、图像条件文本编码器或图像条件文本解码器。下面用自拟的街景例子区分目标，不是模型实测。

| 目标 | 让模型做什么 | 街景例子 | 单靠它容易漏什么 |
| --- | --- | --- | --- |
| ITC，图文对比 | 分别编码后，在候选中找配对 | 照片应接近骑车描述，而不是做饭描述 | 大致主题匹配，不代表动作细节正确 |
| ITM，图文匹配 | 图文交互后判断是否匹配 | “骑车”与“推车”哪个符合画面 | 会判断，不等于会组织回答 |
| LM，语言建模 | 看图和已有前缀，预测后续文字 | 生成“一个人骑车经过路口” | 句子流畅，仍可能漏掉或编出细节 |

原始 BLIP 的 text encoder 和 decoder 共享大部分参数，但 self-attention 层分开；双向理解和因果生成需要不同的信息流。CapFilt 则处理数据：captioner 补描述，filter 筛掉不匹配的原始或生成描述，再用整理后的数据训练新模型。[BLIP §3](https://arxiv.org/abs/2201.12086)

<!-- paper-figure:blip-capfilt -->

比如原始文字是“周末快乐”，生成描述补成“一个人骑自行车”。这可能更适合视觉学习，但如果它把“推车”错写成“骑车”，合成数据也会带来错误。过滤器只能按自己的能力判断，不能把“通过过滤”当作事实认证。一个可行的检查是保留少量人工核对样本，分别统计原始描述和生成描述的错误，而不是只看数据量涨了多少。

ITC 挖出的高相似非配对样本，也只是**值得检查的难负例候选**。照片配了另一句同义描述时，它可能是假负例。改变采样方式和证明样本真的错误，是两件事。

### 过滤更严，数据就一定更好吗？

用 4 条自拟图文配对做一个可核对的小例子：filter 分数分别是 `0.9, 0.8, 0.6, 0.4`，人工核对的正确性是 `对、错、对、对`。这些分数不是模型实测，也不假设已经校准成概率。

| 保留门槛 | 留下几条 | 留下的有多准（precision） | 全部候选保留比例 | 原本正确的留下多少（recall） |
| --- | ---: | ---: | ---: | ---: |
| 0.5 | 3 | 2/3 | 3/4 | 2/3 |
| 0.85 | 1 | 1 | 1/4 | 1/3 |

<!-- path:result -->

门槛从 0.5 提到 0.85，precision 从 2/3 升到 1，但又多丢了一条正确描述（0.6 那条），3 条正确描述只剩 1 条。

如果丢掉的主要是少见场景、长描述或小字，训练集可能变得更干净，也更单一。应按内容类型分别看，而不是只挑一个漂亮的平均值。

```python
def filter_report(scores, verified, threshold):
    if len(scores) != len(verified) or not scores:
        raise ValueError("expected paired, nonempty audit records")
    if not all(0 <= score <= 1 for score in scores) or not 0 <= threshold <= 1:
        raise ValueError("scores and threshold must lie in [0, 1]")
    if any(type(label) is not bool for label in verified):
        raise ValueError("audit labels must be booleans")
    selected = [label for score, label in zip(scores, verified) if score >= threshold]
    correct = sum(selected)
    return {
        "kept": len(selected),
        "precision": correct / len(selected) if selected else None,
        "retention": len(selected) / len(scores),
        "recall": correct / sum(verified) if any(verified) else None,
    }

audit = filter_report([0.9, 0.8, 0.6, 0.4], [True, False, True, True], 0.5)
assert audit == {"kept": 3, "precision": 2 / 3, "retention": 0.75, "recall": 2 / 3}
```

实际使用时，先在开发集上选择阈值，再用没有参与调参的审计集报告结果。原始描述和合成描述要分别统计；重复图片应先分组再切分数据，还要检查 captioner 和 filter 是否会犯同样的错。

上面的代码只计算筛选指标，没有实现 BLIP 训练。筛出的图文对更准确，是否能让下游任务表现更好，仍需另外实验。

## BLIP-2：已经有两个好模型，还缺什么

<!-- path:step -->

视觉编码器会提取特征，LLM 会生成文字，但它们并没有约定同一种输入语言。BLIP-2 在两者之间训练 Q-Former：一组可学习的 query 从视觉特征中取信息，输出固定数量的向量，再投影成 LLM 的输入。论文预训练分为视觉语言表示学习、接入冻结 LLM 的生成学习两个阶段；图像编码器在这两个阶段也冻结。[BLIP-2 §3](https://arxiv.org/abs/2301.12597)

```mermaid
flowchart TD
    A["街景照片"] --> B["视觉编码器<br/>（冻结）"]
    B -->|"图块特征"| C["Q-Former<br/>用 query 读图"]
    C -->|"固定数量的向量"| D["线性投影<br/>（可训练）"]
    D -->|"视觉前缀"| E["冻结的 LLM"]
    F["限速多少？"] --> E
    E --> G["生成回答"]
```

这是第二阶段的简图。顺着“限速多少？”那根箭头看，问题直接交给了 LLM。Q-Former 读图块特征（patch features）时还不知道你要看路牌。它用学到的 query 汇总信息，把输出向量（query outputs）投影成视觉前缀（visual prefix）。如果这一步漏掉了路牌上的数字，LLM 再看到问题时，已经没法回头看原图了。

这里的 query 是模型参数，和你输入的问题是两回事，也不保证一个 query 就对应一个物体。相比逐个图块做投影的 MLP projector，Q-Former 能根据图像内容取舍信息，代价是有些细节可能被舍掉。训练时两端的模型都冻结，不需要一起从头训练。

<!-- paper-figure:blip2-stage2 -->

## 32 个向量：省下输入，不代表保留一切

<!-- path:step -->

论文设置用 32 个 query，隐藏维度 768；这不是所有连接模块都必须遵守的数字。假设视觉输出为 $257\times1024$，Q-Former 输出 $32\times768$，再投影到 LLM 宽度 $D_{\text{LM}}$，则交给 LLM 的是 $32\times D_{\text{LM}}$。投影改变宽度，query 数决定视觉前缀长度。[BLIP-2 §3.1](https://arxiv.org/abs/2301.12597)

下面是形状推算：再加 20 个文本 token，直接接 257 个视觉 token 时前缀长 277，接 32 个时长 52。单层、单头完整 prefill 分数矩阵的元素数从 $277^2=76{,}729$ 变成 $52^2=2{,}704$。这个比值**不是整网加速比**：视觉编码和 Q-Former 也要计算，解码还有另一套成本。

**换回那张周末时刻表。** 这次沿用 [ViT 算例](vit.md#timetable-patches) 的 196 个图块，不传 CLS。问题和提示词合起来仍占 20 个位置。我们想知道：如果只许给语言模型传 32 个视觉向量，还要不要把「末班」那一行单独裁出来？

<!-- widget:timetable-case -->

<!-- path:result -->

直接传，长度是 $196+20=216$；用 32 个查询向量（query）汇总，长度变成 $32+20=52$。按上面同样的方阵口径，元素数从 $46{,}656$ 降到 $2{,}704$。

这里没有把 196 块里的 164 块扔掉。每个 query 都可以从多个位置取信息，**32 是汇总后交出去的向量数**。

要不要裁图，光数格子看不出来。可以固定 32 个 query 和同一句问话，比较整张表和一张同时保留「末班」与时间的局部图。局部图答对了，说明值得检查小字的可读性；裁图也改变了字的大小和干扰项，还不能断定是 query 太少。

在街景中，汇总表示可能足以描述“人在骑车”，却未必留下限速牌上小字的细节。要知道瓶颈在哪里，可以固定模型其余部分，比较更高分辨率、更多 query 和局部裁剪分别改善了什么；别同时换三个设置后把效果全归给 query 数。

## 同一组 query，三种可见范围

<!-- path:optional -->

第一阶段不只是把三个 loss 相加。要避免信息泄漏，还得控制 query 和文本能不能互相看见：

<!-- paper-figure:blip2-qformer -->

| 目标 | query 看文本？ | 文本看 query？ | 文本看文本？ |
| --- | --- | --- | --- |
| ITC | 不可以 | 不可以 | 双向 |
| ITM | 可以 | 可以 | 双向 |
| ITG，图像条件生成 | 不可以 | 可以 | 只能看当前位置及以前的输入 |

这是 [BLIP-2 的 attention mask 设计](https://arxiv.org/abs/2301.12597)。ITC 先各自编码再匹配；ITM 允许充分交互；ITG 不能偷看未来答案。生成训练中，当前位置输入 token 的输出预测下一个 token，所以允许看“自己”不等于答案泄漏。

我们把它缩成 2 个 query、3 个文本位置的教学代码。`True` 表示允许读取；它不是某个框架通用的布尔 mask 约定。

```python
def visibility_mask(objective, query_count, text_count):
    if objective not in {"itc", "itm", "itg"}:
        raise ValueError("Expected itc, itm, or itg")
    if min(query_count, text_count) < 1:
        raise ValueError("Both sequence lengths must be positive")
    total = query_count + text_count
    mask = []
    for row in range(total):
        row_is_query = row < query_count
        allowed = []
        for column in range(total):
            column_is_query = column < query_count
            if objective == "itm":
                visible = True
            elif objective == "itc":
                visible = row_is_query == column_is_query
            elif row_is_query:
                visible = column_is_query
            else:
                visible = column_is_query or column <= row
            allowed.append(visible)
        mask.append(allowed)
    return mask

generation_mask = visibility_mask("itg", 2, 3)
assert generation_mask[0] == [True, True, False, False, False]
assert generation_mask[3] == [True, True, True, True, False]
```

它只演示 query/text 的 self-attention，不包括读图的 cross-attention、padding 和真正的 Transformer。把 ITG 改成全双向后，训练 loss 可能更低，却是在用推理时拿不到的未来文字答题。

<!-- widget:step-qformer-masks -->

ITC 的相似度还要处理“多个 query 对一个文本”。[官方实现](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2_qformer.py)先算每个 query 与文本的相似度，再取最大值；ITM 则平均各 query 的二分类 logits。假设两个 query 的配对分数为 `[0.8, 0.1]`：max 是 0.8，mean 是 0.45。它们表达的偏好不同，不能顺手替换；这些分数也不意味着 query 已经学成两个明确的物体槽。

## InstructBLIP：先告诉它要看什么

<!-- path:step -->

同一张照片，问“画面里有什么”和问“路牌写了什么”，希望保留的细节不同。InstructBLIP 把指令同时交给 Q-Former 和 LLM，让视觉汇总也受问题影响。它从 BLIP-2 预训练模型继续做 instruction tuning，而不是每个新任务都重跑两阶段预训练。[InstructBLIP §2](https://arxiv.org/abs/2305.06500)

```mermaid
flowchart TD
    instrA["街景照片"] --> instrB["图块特征<br/>（可复用）"]
    instrB --> instrC["Q-Former<br/>根据问题读图"]
    instrQ["限速多少？"] --> instrC
    instrC --> instrD["投影后的<br/>视觉前缀"]
    instrD --> instrE["LLM"]
    instrQ --> instrE
    instrE --> instrF["回答"]
```

还是问“限速多少？”，这次多了一根指向 Q-Former 的箭头。原来的 Q-Former 读图时就知道要找路牌上的数字了，并没有多加一个模型。

如果下一问是“路边停了几辆车？”，哪些计算可以省下来？照片和预处理都没变，冻结的视觉编码器算出的特征可以复用。但这次要找的是车，受指令影响的 query 输出（instruction-aware query outputs）通常得重算。只按图片缓存上一次的视觉前缀，就可能把读路牌时选出的信息拿去数车。

<!-- paper-figure:instructblip-qformer -->

任务数据怎么混也很重要。论文采用数据集大小的平方根加权，并有个别人工调整。用一个自拟例子比较：两个数据集分别有 100 和 10,000 条，按样本数混合约为 `1 : 100`，每个数据集等概率为 `1 : 1`，平方根权重则为 `1 : 10`。它只改变各数据集在训练中出现的比例，不代表被调高的小数据集就更重要；仍要分别看各任务的验证结果。

### 怎样验证“先告诉它看什么”有用？

不要只比较两个名字不同的 checkpoint。先固定视觉骨干、LLM、query 数、图片预算、训练步数和数据，再设计两条可对照的连接路径：

| 训练 / 测试设置 | Q-Former 收到问题？ | LLM 收到问题？ | 想回答什么 |
| --- | --- | --- | --- |
| A：不做指令感知的连接路径 | 否 | 是 | 统一视觉摘要够不够用 |
| B：指令感知的连接路径 | 是 | 是 | 汇总阶段知道问题是否有帮助 |
| B 的测试期干预 | 故意换成另一问题 | 保持原问题 | 输出对连接路径输入是否敏感 |

最后一行是干预，不是公平训练对比：它引入了分布变化，只能作为诊断。若 A、B 的训练数据、可训练模块也不同，就不能把全部差异归因于 instruction-aware Q-Former。

准备同图多问的测试组：问主要物体、数量、小字、空间关系；再按图片来源或模板分组留出，避免同图改问法泄漏到测试集。分别报告任务表现、视觉 token 数和延迟。图像特征可以缓存，带问题的 query 输出不能跨问题直接复用；缓存键至少要包含图片预处理、编码器 / 连接模块版本和问题。

InstructBLIP 原论文区分用于指令训练的数据集与留出的数据集；“held-out dataset”仍要继续检查图片重叠，不能只凭数据集名字不同就断言无泄漏。[实验范围](https://arxiv.org/abs/2305.06500)

这是一份可以实施的消融方案，不是本站已经跑过的训练结果。冻结与目标 mask 怎么检查，可以继续看[多模态微调](vlm-finetuning.md)。

## 冻结模型，不是删掉反向传播

<!-- path:optional -->

[InstructBLIP 的 Vicuna 实现](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2_vicuna_instruct.py)冻结视觉骨干和 LLM，训练连接路径，包括 query、Q-Former 和 LLM 投影。别只根据“只训练 Q-Former”这句简写统计参数，具体配置还要看可训练参数列表。

设视觉前缀 $z=g_\theta(I)$，冻结 LLM 为 $f_\phi$，则：

$$\frac{\partial L}{\partial\theta}
=\frac{\partial L}{\partial f_\phi}\frac{\partial f_\phi}{\partial z}\frac{\partial z}{\partial\theta}.$$

$\phi$ 不更新，但中间的 $\partial f_\phi/\partial z$ 仍然需要。把整个 LLM 前向包在 `no_grad` 中，会断开连接模块需要的梯度。省掉的是冻结参数的梯度和优化器状态，不是 LLM 前向、所有激活或所有反向计算。

再缩成一个标量：$z=\theta x$，$f(z)=az$，$L=(az-y)^2$。固定 $a=2,x=3,y=1,\theta=0.5$，有 $\partial L/\partial\theta=2(3-1)\times2\times3=24$。下游的 $a$ 没训练，梯度照样要经过它。这个例子也解释了为什么“可训练参数很少”不等于训练显存很少。

## 最后看的是信息有没有真的用上

<!-- path:optional -->

去掉或打乱图片、只改关键数字或动作，这些对照各能说明什么、不能说明什么，统一列在[多模态首页的对照表](README.md#modality-checks)。针对连接模块，还可以补两条检查：

- 同一张图换不同问题，看抽出的特征能否服务不同任务；注意力热图本身不能证明因果关系。
- 分别测试小字、计数和空间关系，看压缩时哪类信息丢得最多，不只看一个平均分。

这些是可以自己设计的检查，不是三篇论文的统一 benchmark。BLIP 的数据和目标、BLIP-2 的连接瓶颈、InstructBLIP 的指令感知，分别提供了不同的改动位置。先知道当前失败在哪儿，再决定换数据、增大视觉输入，还是改连接模块。
