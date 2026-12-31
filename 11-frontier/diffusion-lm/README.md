# 扩散语言模型（dLLM）：不从左到右，整块去噪

**中文** · [English](README.en.md)

> 阅读时间：约 7 分钟 · 最近审阅：2026-10

<span id="word-puzzle" data-language-landmark></span>周末跟朋友做报纸上的成语填字。看完提示，你俩先填出了「七□八□」。还剩两格，你填第二格，朋友填第四格，写完再给对方看。**你写了「上」，朋友写了什么？**

![左边从左往右一格格填出七上八下，每一步只看左边；右边先填有把握的七和八，再填成七上八下；最下面两格各猜各的，填成了七上八舌，打了叉](../assets/scene-fill-in.svg)

朋友写了个「舌」。你想的是「七上八下」，朋友想的是「七嘴八舌」。各自想的都对，拼出来却是「七上八舌」。换个人来，说不定还会想到「七手八脚」。

<span id="paired-blanks" data-language-landmark></span>要是多玩几次，有多大机会拼错？假设只许填「七上八下」和「七嘴八舌」。你俩各抛一枚公平的硬币，正面选第一个成语，反面选第二个，各自只写自己负责的那个字。

你写「上」的概率是 $1/2$，朋友写「舌」的概率也是 $1/2$。两枚硬币互不影响，所以拼出图里这个错答案的概率是 $1/2\times1/2=1/4$。还有一种错法「七嘴八下」，加在一起，**四种组合里有两种不对，正好一半。**

现在只改一条规则：让朋友看过你写的字再填。你写「上」，在这两个备选里，朋友就只能写「下」。你写「嘴」，那就得接「舌」。

在「七□八□」这个提示下，用 $A$ 表示第二格，$B$ 表示第四格。两人各猜各的，用的是 $P(A)P(B)$。看过第一笔再填，第二笔的概率就要跟着变：

$$
P(A,B)=P(A)\,P(B\mid A).
$$

只看提示，「舌」和「下」各占一半。看过你写的「上」，按这道题的规则，再填「舌」的概率就是 0。前面算出的五成只是抛硬币时拼错的概率。

自回归模型通常从左往右写，每一步都能看到前面选了什么。扩散语言模型从带噪的文本出发，分几轮把它还原。这一组先讲掩码扩散（masked diffusion）：把空格记成 `[M]`，模型一轮可以给每个空格都提个建议。**哪些建议要马上写进答案？** 这就回到了刚才的填字游戏。

## 两种写法，同一句话

<span id="tea-steps" data-language-landmark></span>试着生成 `the tea is cold`。为了数清步骤，先假设一个词正好是一个 token，不算结束标记。下面两种写法都可以用 Transformer。

```text
自回归：每步落 1 个，只看左边
the → the tea → the tea is → the tea is cold

掩码扩散：每步预测所有空位，按采样规则揭开一部分
[M] [M] [M] [M] → the [M] is [M] → the tea is cold
```

第一种写法用了四步。第二种只用了两轮：先在第一格和第三格写下 `the` 和 `is`，就像先填「七」和「八」。下一轮填 `tea` 时，左边有 `the`，右边已经有了 `is`。可要是这一轮独立选出 `tea` 和 `cold`，两边就都看不到对方刚选的词。

**同时给出预测，和同时采纳预测，是两件事。** 采样器可以先留下 `tea`，把最后一格留给下一轮。这样最后一格多了一条线索，代价是模型得再跑一遍。[MDLM 的算例](mdlm-walkthrough.md)用两句话把这笔概率账算得更细。

| | 自回归 | 掩码扩散（整段） | 分块扩散（block diffusion） |
| --- | --- | --- | --- |
| 每步做什么 | 用左边预测下一个 | 双向读整段，预测所有空位 | 块与块之间从左到右，块内像整段扩散 |
| 每步确定几个 token | 常规解码为 1 | 由步数或自适应采样规则决定 | 在当前块内确定一个或多个 |
| KV cache | 已处理前缀可精确复用 | 上下文变化时，不能直接复用整段旧 KV | 若前面的块看不到后面的块，已完成块的 KV 可精确复用；当前块另算 |
| 输出长度 | 遇到 EOS 或达到长度上限停止 | 通常事先给定 | 按块往后延 |
| 例子 | GPT、LLaMA | LLaDA 8B | BD3-LM、LLaDA2.0、DiffusionGemma |

> 纸上填好的「七」不用再写一遍，模型却可能每轮都把整块重新算一遍。哪几格先保留也由采样规则决定，不一定挑最有把握的。所以刚才四步变两轮，不能直接换算成两倍速度。

把这句话拉长到一整段，重复计算就贵了。分块扩散把长文切成几块，写完一块再写下一块。只要旧块不看新块，新内容就不会改变旧块的表示，之前算好的键和值可以接着用。块内还在填空的部分，仍要考虑上下文变化。

还有一个容易混的地方：**分块说的是一次处理多长，掩码说的是怎样把原文弄乱。** 换成 `[M]` 是一种加噪方式。DiffusionGemma 也分块，但按 Google 的介绍，它会从词表里均匀抽取 token 来替换原词，也可能恰好抽到原词。这叫均匀态扩散（uniform-state diffusion），不能原样套用掩码扩散的所有公式。详见[噪声加在哪里](masked-diffusion.md)。

图像里常见的连续扩散通常从高斯噪声出发，另一条相关路线见 [Qwen-Image 的 flow matching](../../03-multimodal-learning/image-generation.md)。文本也有在词向量上做连续扩散的工作；这里主要讨论的 LLaDA、Dream、LLaDA2.0 和 DiffusionGemma 则在离散 token 上建模。

<span id="tea-loss" data-language-landmark></span>刚才我们在生成句子。训练时正好反过来：已知原句是 `the tea is cold`。让每个位置独立地以 $t=0.5$ 的概率被遮住，假设这一次恰好得到 `the [M] is [M]`。如果模型给原词 `tea` 和 `cold` 分配的概率分别是 0.4 和 0.5，这次预测该扣多少分？

只算两个空的交叉熵，用自然对数把两项加起来：$-\ln 0.4-\ln 0.5\approx1.609$。当遮盖概率随时间线性增加时，还要乘 $1/t=2$。保留到最后一步再四舍五入，这句话的总损失约为 **3.219**。

为什么要乘 2？四个词，每个词都有一半的机会被遮住，平均只有两个词参与计分。要是遮盖概率降到 $1/4$，平均只算一个词，权重就变成 4。这样补偿的是参与计分的词数，并不意味着两次填空一样难。

[训练目标那一篇](masked-diffusion.md)接着用这杯茶做推导：为什么换着位置遮词，相当于对不同的填词顺序取平均？为什么得到的是负对数似然（NLL）的上界？

从填好四个词，到写出一段完整的答案，还有两个实际问题。**写得准吗？** LLaDA 作者报告，从零训练的 8B 模型在不少基准上能接近同量级的 AR 模型。也有厂商在自家同系列模型上测出了质量差距。

**写得快吗？** 并发很低时，AR 每一步可能都要花不少时间等显存把权重读出来。一次读进来，顺便多预测几个位置，有机会用上原本闲着的算力。并发高了，AR 也能把许多请求合在一起算。这时要比较的是**同等质量下，一秒真正能交付多少个 token**。

## 时间线

从 Google 在 2025 年 5 月展示的 Gemini Diffusion、Inception 的 Mercury 系列，到 2026 年 6 月开放权重的 DiffusionGemma，这些模型用的噪声和解码方法并不完全相同，有些细节还没公开。读下面的时间线时，可以留意两件事：模型怎样学会填空，后来又怎样少算几轮。

| 日期 | 事件 | 一句话 |
| --- | --- | --- |
| 2019-04 | [Mask-Predict](https://arxiv.org/abs/1904.09324) | 翻译里先并行预测全部目标词，再反复遮住最没把握的重填（EMNLP 2019） |
| 2021-07 | [D3PM](https://arxiv.org/abs/2107.03006) | 离散扩散框架，包括吸收态：在前向加噪过程中，一旦变成 `[M]` 就保持遮盖 |
| 2021-10 | [ARDM](https://arxiv.org/abs/2110.02037) | 任意顺序自回归和吸收态扩散是同一类模型的特例（ICLR 2022） |
| 2023-10 | [SEDD](https://arxiv.org/abs/2310.16834) | score entropy；困惑度比之前的扩散 LM 低 25–75%，胜过 GPT-2（ICML 2024） |
| 2024-06 | [MDLM](https://arxiv.org/abs/2406.07524)、[RADD](https://arxiv.org/abs/2406.03736) | 训练目标化简为掩码语言模型（MLM）损失的加权平均；在这类设定下，预测原词可以不显式输入时间步 |
| 2024-10 | [SMDM 的 scaling law](https://arxiv.org/abs/2410.18514) | 原实验中，同验证损失约需 AR 16 倍计算；不是所有扩散模型的固定倍率 |
| 2025-02 | [LLaDA](https://arxiv.org/abs/2502.09992) | 8B 从零训练 2.3T token；作者报告与同数据 AR 基线的扩展趋势相当 |
| 2025-03 | [Block Diffusion](https://arxiv.org/abs/2503.09573) | 块间自回归、块内扩散，已完成的块能精确缓存（ICLR 2025） |
| 2025-05-20 | [Gemini Diffusion](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-diffusion/) | 实验性演示，需排队申请；模型页自报平均 1479 tokens/s，不计固定开销 |
| 2025-05 | [Fast-dLLM](https://arxiv.org/abs/2505.22618) | 近似 KV cache 加按置信度并行落 token；自报 LLaDA 吞吐最多提高 27.6 倍（生成长度 1024） |
| 2025-06 | [Mercury 技术报告](https://arxiv.org/abs/2506.17298) | Mercury Coder Mini / Small 在 H100 上 1109 / 737 tokens/s，报告说数字来自 Artificial Analysis 的独立测评 |
| 2025-09 | [Fast-dLLM v2](https://arxiv.org/abs/2509.26328) | AR 权重转换为分块扩散，结合块级和子块缓存；[比较条件](ar-and-diffusion.md) |
| 2025-10；2026-03 修订 | [Planned Diffusion](https://arxiv.org/abs/2510.18087v2) | 同一模型用 AR 生成计划，再用扩散展开内容；计划开销也计入延迟 |
| 2025-10 | [性能刻画](https://arxiv.org/abs/2510.04146) | 第三方测 LLaDA 对 LLaMA-3：batch 一大，AR 吞吐更高 |
| 2025-12 | [LLaDA2.0](https://arxiv.org/abs/2512.15745) | 从 AR 模型转换的 16B 和 100B MoE；SGLang 2025-12-19 起支持 |
| 2026-02 | [LLaDA2.1](https://arxiv.org/abs/2602.08676)；[Mercury 2](https://www.inceptionlabs.ai/blog/introducing-mercury-2)（02-24） | LLaDA2.1 能改已落下的 token；Mercury 2 自报 Blackwell 上 1009 tokens/s |
| 2026-06-10 | [DiffusionGemma](https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/) | 开放权重 26B A4B MoE；自报最多快 4 倍，质量低于同规格 Gemma 4 |
| 2026-09-08 | [Mercury 2.5](https://www.inceptionlabs.ai/blog/introducing-mercury-2-5) | 自报 1107 tokens/s，没写 GPU 型号 |
| 2026-10-13 | [重新检查 16× 训练差距](https://arxiv.org/abs/2610.17590v1) | 预印本：评分方法和分块架构都会影响倍率，不能直接外推到前沿规模 |

## 哪些比较确定，哪些还在变

比如，看到「每轮能写 4 个 token」，我会先找同一个模型每轮只写 1 个时的成绩。两次生成的长度、块大小和任务一样吗？多写几个词以后，答对的题还剩多少？下面把能直接对照的结果和还缺的实验分开列。

| 比较确定 | 还在变 | 接下来看什么信号 |
| --- | --- | --- |
| 在各位置独立、均匀随机遮盖的连续时间设定下，按 $1/t$ 加权的目标给出负对数似然的上界，也等于对所有填词顺序取平均的 AR 损失：RADD（2024-06）、ARDM（2021-10） | 掩码和均匀态哪个更好：Sahoo 等（2026-02）在 1.7B 上发现均匀态困惑度更差、GSM8K 却更好；Google 的开发者指南说 DiffusionGemma 用均匀态，第三方的 Asaria 等（2026-06）则称它为掩码扩散 | 更大规模、同数据的跨家族对照；DiffusionGemma 的技术报告 |
| 达到相近的验证损失，[SMDM 的实验](https://arxiv.org/pdf/2410.18514#page=5)中掩码扩散约需 AR 的 16 倍训练算力（$6\times10^{18}$–$10^{20}$ FLOPs） | 下游任务上的扩展：LLaDA 自报到 $10^{23}$ FLOPs 与同数据 AR 相当；数据重复多轮时扩散反超（Prabhudesai 等，2025-07） | 10B 以上、同数据同计算、公开 checkpoint 的对照 |
| 每轮固定填多个词可能影响准确率：Kim 等（2025-10）在生成长度 128、块大小 32 的设置下，每步 4 个时 GSM8K 73.6 → 61.7。另外，Feng 等对最坏情况 HMM 证明了线性步数下界，但有反向过程和学习误差假设，不能直接套到所有推理任务上（[适用范围](decoding-and-speed.md)） | 按情况决定填几个、能否回头改：Fast-dLLM 的置信度阈值、LLaDA2.1 的编辑、DiffusionGemma 自报每次前向 15–20 个 token | 第三方测的“同等质量下平均每步确定几个 token” |
| 双向上下文在变化时，旧 KV 通常也会变；分块注意力隔离了已完成前缀，可以精确复用：[缓存例子](ar-and-diffusion.md) | 块多大合适，当前块近似缓存的误差有多大 | 主流引擎里的稳定接口和公开基准：SGLang（2025-12 起）、vLLM（DiffusionGemma 指南给了 `vllm serve` 命令） |
| 低并发下，扩散可以利用 AR decode 未充分使用的算力；Kim 等测到并发升高后优势缩小 | 不是所有实现都如此；Fast-dLLM v2 自报高 batch 仍有优势，[条件见这里](ar-and-diffusion.md) | 第三方在同硬件、同引擎、多个并发档位、同等质量下的对照 |
| 厂商自己的同族对比里质量更低：DiffusionGemma 模型卡上 AIME 2026 69.1% 对同规格 Gemma 4 的 88.3%；Gemini Diffusion 的 GPQA Diamond 40.4% 对 2.0 Flash-Lite 的 56.5% | 从 AR 权重转换能否补上差距：LLaDA2.0-flash 自报平均 73.18，原模型 Ling-flash-2.0 是 72.15 | 转换后的模型在推理和长上下文任务上与原模型的差距 |

拿生成长度 128、块大小 32 的那组实验来说，GSM8K 得分从 73.6 降到 61.7，差了 11.9 个百分点。这个差距只说明当时那种填法在那组题上付出了代价，不能拿开头抛硬币的概率去预测它。

训练成本也得看比较条件。SMDM 的 16 倍比较的是达到相近验证损失所用的算力。2026 年 10 月的预印本又检查了评分方法和架构对这个数字的影响，见[AR 对比与近期进展](ar-and-diffusion.md)。换一套评测方法，别直接沿用这个倍率。

## 接下来看什么

如果要自己复现一次，可以把「扩散快不快」拆成下面几个更具体的问题。

- **哪种负载下更快？** 截至 2026 年 10 月，这里引用的加速数字不少来自 batch 为 1 的实验或厂商自报。更有说服力的做法是请第三方固定硬件、推理引擎和输出质量，逐档提高并发，看看从哪一档开始优势消失。
- **转换训练和 RL 能补多少？** [d1](https://arxiv.org/abs/2504.12216)（2025-04）给掩码扩散设计了 diffu-GRPO，LLaDA2.1（2026-02）加入了大规模 RL。可以重点看 DiffusionGemma 与 Gemma 4 在推理和长上下文任务上的差距能否缩小。
- **请求要不要互相等？** SGLang 的 dLLM 调度默认用先完成先退出（FDFO）：一个请求的当前块一解完就离开批次，不用等同批里慢的请求（[SGLang 文档](https://lmsysorg.mintlify.app/docs/supported-models/diffusion_language_models)，截至 2026-10）。要比较 SGLang 和 vLLM 在高并发下跑 DiffusionGemma 的表现，还得看相同负载下的吞吐和尾延迟。这里引用的资料没有给出这组对照。
- **数据不够时呢？** Prabhudesai 等（2025-07）发现数据重复多轮时扩散更划算；高质量数据成为瓶颈时，这一点能否在更大的模型上成立？
- **让扩散只写草稿呢？** DFlash 用扩散模型一次提出多个候选 token，再交给 AR 模型验证。用严格保持目标分布的验证规则，最终仍按 AR 模型的分布采样。这条路会比直接用扩散模型生成更早普及吗？

## 这一组怎么读

如果对「填空」还不熟，可以先看 [BERT](../../00-foundations/core/bert.md)（遮盖与双向 encoder）、[语言模型目标](../../00-foundations/deep-dives/language-model-objective.md)（自回归的似然和训练、生成的错位）。想弄清速度差异，再看[解码策略](../../00-foundations/core/decoding.md)、[KV cache](../../00-foundations/deep-dives/kv-cache-and-inference.md)和 [roofline 与 decode 的 batch](../../12-infra/performance.md#decode-batching)。

几个容易混淆的方向也可以对照着读。[DFlash](../../00-foundations/deep-dives/dflash.md)把分块扩散用作 AR 模型的草稿模型；[MTP](../../00-foundations/deep-dives/multi-token-prediction.md)讲一次预测多个 token 的训练目标；[测试时计算](../test-time-compute/README.md)问的是多花推理计算能换来多少质量，ReMDM 这类能重新遮盖、再填一次的采样器就是个例子。

1. [掩码扩散在训练什么](masked-diffusion.md)：前向遮盖、$1/t$ 加权，和 BERT 的 MLM 差在哪里；用两个 token 手算“目标等于所有顺序的平均”；LLaDA 的规模和扩展说法该怎么读
2. [MDLM：从训练到生成](mdlm-walkthrough.md)：用两句话手算训练损失和揭开概率；为什么预测正确的边缘分布，仍可能写出相互矛盾的词
3. [解码步数、缓存与真实速度](decoding-and-speed.md)：逐步填空和重遮，一步落几个，KV cache 为什么失效、分块扩散怎么补；用教学模型在同一张 H100 上手算低并发和高并发的账；厂商数字和第三方测量；和 DFlash 的关系
4. [自回归与扩散：怎么比较，又怎么结合](ar-and-diffusion.md)：条件对照、分块缓存的小例子、AR 规划与扩散生成，以及近期论文的结果和限制
5. [缓存与上下文复用](context-reuse.md)：固定 KV 不代表固定 attention 输出；用小算例比较 E2D2、FlashBlock、MAGE 省掉的计算与引入的误差
6. [复习题](review.md)：常见问题和自检
