# 语言模型目标、训练与生成

**中文** · [English](language-model-objective.en.md)

> 阅读时间：约 9 分钟 · 最近审阅：2026-10

天气记录只写了 `rain stops`。假设每个词是一个 token，末尾加结束标记 EOS，不加开头标记。读到 `rain` 时，正确答案是 `stops`；读到 `rain stops` 时，正确答案是 EOS。记录有三个位置，却只给了两个可以打分的预测。

<span id="_1"></span>

## 训练和生成为什么节奏不同？ {#_2}

<!-- path:step -->

训练与生成使用同一个参数化分布：

$$p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t})$$

给模型同样的前缀 `rain`。训练时我们手里有原文，可以一次算出两个位置的预测，再跟原文核对；因果掩码（causal mask）不让预测位置偷看右边的答案。生成时没有标准答案：如果第二个词选了 `falls`，第三个词就得接着 `rain falls` 往下写。

<div class="compact-table" markdown="1">

| 阶段 | 哪些词已经知道？ | 这一步做什么？ |
| --- | --- | --- |
| 训练 | 整条记录 | 并行算各位置的预测，和右边一格的目标算 loss。 |
| 推理：prefill | 用户给的整段前缀 | 并行处理前缀，建好 KV cache；末位置给出下一个词的分布。 |
| 推理：decode | 前缀和刚选出来的词 | 读取已有的 KV cache，算下一个词的分布，再选词。 |

</div>

训练要保存或重算反向传播用的激活。长前缀的 prefill 往往受计算量限制；小 batch 的 decode 则常常在等显存读数，而且一步要等上一步选完词。实际瓶颈取决于硬件、序列长度和 batch，可以用 [roofline](../../12-infra/performance.md#roofline) 核对。

## Cross-entropy 没有替你决定“什么重要” {#cross-entropy}

<!-- path:step -->

单个位置的 loss：

$$\ell_t=-\log p_\theta(y_t\mid x_{\le t})$$

回到天气记录。位置从 1 开始数，$y_t=x_{t+1}$，也就是用**下一格**的词给这一格打分。

| 读到哪儿 | 要预测的词 | 假设模型给它的概率 | 这一项 loss（自然对数） |
| --- | --- | ---: | ---: |
| `rain` | `stops` | 0.8 | $-\ln 0.8\approx0.223$ |
| `rain stops` | EOS | 0.5 | $-\ln 0.5\approx0.693$ |

<!-- path:result -->

这两项平均约 0.458。模型对「该不该停」更没把握，这一项就贡献了更多损失。

这里没有起始标记，所以不计预测 `rain` 的损失；也没有 EOS 之后的目标。

对 logits 的梯度是 $p-e_{y_t}$，其中 $e_{y_t}$ 是 $y_t$ 的 one-hot 向量。把所有位置的 loss 相加时，频繁 token 和长样本会贡献更多项。因此，数据混合、样本加权（sample weighting）与 loss masking 都会影响训练目标，不能只把它们当作脚本里的实现细节。

一条长答案会不会压过一条短答案？设短答案有 20 个有效 token，平均 loss 是 1.0；长答案有 200 个，平均 loss 是 2.0：

| 怎么平均 | 算式 | 结果 |
| --- | --- | ---: |
| 所有 token 一起平均 | $(20\times1.0+200\times2.0)/220=420/220$ | 约 1.91 |
| 每条先平均，再按样本平均 | $(1.0+2.0)/2$ | 1.5 |

<!-- path:result -->

按 token 平均时，长答案占 $200/220\approx91\%$ 的权重，结果几乎就是它自己的 2.0；按样本平均时，两条各占一半。

哪种合适，要看你想让模型更重视什么，公式不会替你选。梯度累积时，几个 microbatch 之间也有同样的问题，见[一次训练](training-step.md#token-mean)。

Perplexity 是平均 token negative log-likelihood 的指数：

$$\text{PPL}=\exp\!\left(\frac{1}{N}\sum_t \ell_t\right)$$

先代两个数。每个 token 的平均 NLL 是 2 nats 时，PPL 是 $e^2\approx7.39$，大致像每一步都在 7.39 个同样可能的 token 里挑。模型若对词表里 $V$ 个 token 一律给 $1/V$，每步 NLL 都是 $\ln V$，PPL 正好等于 $V$。

不同 tokenizer 的 token 单位不同，perplexity 不能直接横向比较。看一个教学用的例子（不是实测）：同一段 100 bytes 的文本，两个模型给整段的总 NLL 都是 100 nats，只是 tokenizer 切法不同：

| tokenizer 切成 | 每 token NLL | PPL | bits per byte（bpb） |
| --- | ---: | ---: | ---: |
| 25 个 token | 4 nats | $e^4\approx54.6$ | $100/(100\ln2)\approx1.44$ |
| 50 个 token | 2 nats | $e^2\approx7.39$ | $100/(100\ln2)\approx1.44$ |

<!-- path:result -->

两个模型给整段文本的概率一样，PPL 却差了 7 倍多：切得越碎，每个 token 越好猜。

把总 NLL 换成 bits，再除以 byte 数，单位就固定在同一段 bytes 上；[GPT-2 报告 §3.1](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 也按字符、byte 或词这类固定单位报告结果。bpb 也有边界：按 [UTF-8 的编码规则](https://www.rfc-editor.org/rfc/rfc3629#section-3)，ASCII 字符占 1 byte，大多数中日韩汉字占 3 bytes。同样的内容换一种语言写，byte 数就变了，跨语言比较 bpb 仍要小心。

## 训练用真实前缀，生成靠自己的输出 {#_3}

<!-- path:step -->

训练时模型总在真实前缀上预测（teacher forcing）；生成时它必须在自己的输出上继续。这种错位常被称为 exposure bias，例子见 [Seq2Seq](../core/seq2seq.md)。某一步的小概率错误可能把后续上下文带到训练数据很少覆盖的区域。

考虑用 RL 改善生成之前，先检查问题来自哪里：

1. 训练数据没覆盖目标行为；
2. loss mask 或模板错误；
3. sampling 策略不合适；
4. 长程目标无法由逐 token likelihood 表达。

可以先让模型给参考答案打分。如果 log-likelihood 很低，说明在当前输入和模型下，这个答案不太可能被生成，但还不能确定是训练数据没覆盖；模板、训练目标和模型能力等也要检查。如果参考答案的概率并不低，实际采样却经常出问题，再重点检查 temperature、top-p 等设置。这个对照是排查线索，不能单凭一个分数定位原因。

第 4 类最直接指向 sequence-level preference 或 RL objective；如果问题正是模型自己的输出把上下文带离训练分布，在模型自己生成的前缀上训练（on-policy 数据、RL 等）也值得考虑。

## 缓存必须和完整前向等价 {#cache}

<!-- path:optional -->

增量解码必须与一次性前向在数值容差内一致。位置、mask 或 K/V 顺序稍有错误，模型仍可能写出通顺的句子，logits 却已经变了；所以要逐步比较 logits，不能只看文本像不像。逐项排查清单见 [KV cache 一篇](kv-cache-and-inference.md#cache-checks)，[`../code/test_model.py`](../code/test_model.py) 有对应的等价性测试。

<span id="_4"></span><span id="factorization"></span>

<span id="self-check"></span>

## Post-Training 到底改变了什么 {#post-training}

<!-- path:step -->

SFT、preference learning 与 RL 并没有换一种模型。它们在同一个自回归分布上改变：训练样本来自哪里、哪些 token 计入 loss、不同输出如何被比较、回报如何分配给整条 trajectory。

下一步，把这条天气记录和另一条[拼进同一个序列](pretraining-pipeline.md#weather-pack)。如果想换到指令和偏好数据，再读[后训练](../../05-post-training/)。
