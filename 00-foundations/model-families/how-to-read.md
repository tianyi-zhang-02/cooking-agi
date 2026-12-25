# 拿到一份模型报告，我会怎么读

**中文** · [English](how-to-read.en.md)

读完报告，记住“用了 GQA、用了 MoE”不难。更有用的是能回答：为什么在这里用？如果不这样做，哪个瓶颈会先出现？实验真的隔离了这个改动吗？

这篇不做模型排名。我们用一个简化 decoder 的例子，练习把文字、张量和实验连起来。

## 先认准你在读哪一个模型 {#_1}

<!-- path:step -->

同一家族可能有不同代、不同尺寸、base / instruct，以及不同模态版本。先写下报告版本、checkpoint、公开 config 和代码 revision。不要拿一个版本的结构解释另一个版本的成绩。

| 先记下来 | 后面要检查什么 |
| --- | --- |
| 任务与约束 | 主要改善质量、长度、显存，还是延迟？ |
| 结构配置 | 层数、hidden size、Q / KV heads、FFN 类型 |
| 训练过程 | 数据、目标、预算、Post-training 是否同时变化？ |
| 评估条件 | 提示词、采样次数、输出预算、工具权限是否一致？ |

## 沿着一个 token 看计算 {#token}

<!-- path:step -->

```mermaid
flowchart TD
    A["Token IDs"] --> B["Embedding: B × T × D"]
    B --> C["Norm → Attention → Residual"]
    C --> E["Norm → FFN → Residual"]
    E --> F["重复 L 层"]
    F --> G["输出投影 → vocabulary logits"]
```

这是一个常见 pre-norm decoder 的简图，不是所有模型的统一模板。记 $B$ 为 batch、$T$ 为长度、$D$ 为 hidden size。每到一个模块，就问：形状变了吗？有没有跨 token 交换信息？哪些状态需要留给下一次生成？

比如 FFN 通常逐 token 计算，而 attention 汇总可见 token 的信息。把这两个作用分清，比背住它们的缩写更有用。

## 用 GQA 算一次账 {#gqa}

<!-- path:step -->

假设 query 有 16 个头，KV 有 4 个头，每个头维度为 64。一个位置仍有 16 组 query，但每组 KV 由 4 个 query 头共享。再取单请求、4,096 个 token、24 层、BF16，按 $2BTLH_{\mathrm{KV}}d_hs$ 算 KV cache：16 个 KV 头是 384 MiB，4 个是 96 MiB。[GQA 原论文](https://arxiv.org/abs/2305.13245)

这一步要练的是：先找出改动省的是哪一笔，再问其他开销还剩多少。KV 缓存降为四分之一，**不是把整个模型显存或请求延迟降为四分之一**。公式里每个符号的含义、可以改数字的代码，以及为什么权重、激活并不都按缓存的比例缩小，在 [Llama 的 GQA 一节](llama.md#gqa-cache)里完整算过一遍。滑动窗口、量化或特殊缓存结构要另算。

## 分开看 prefill 和 decode {#prefill-decode}

<!-- path:step -->

- **Prefill**：处理已有 prompt。一次输入很多 token，重点看长度、batch、attention 实现和首 token 延迟。
- **Decode**：继续生成。每轮新增 token，会读取缓存；长上下文、小 batch 等情况下，内存访问可能很重要。batch 变大以后为什么会转向算力受限，见[性能：decode 的 batch](../../12-infra/performance.md#decode-batching)。

还用第三步里 4 个 KV 头的配置算一次。每个 token 的 K/V 在 24 层里共占 $2\times24\times4\times64\times2=24{,}576$ bytes，也就是 24 KiB。先 prefill 一个 4,096 token 的 prompt，再跑 256 个 decode 步，每步送入一个新 token：

| 阶段 | 做了什么 | KV cache 的读写 |
| --- | --- | --- |
| Prefill | 一次前向处理全部 4,096 个位置 | 写入 96 MiB |
| 第 1 个 decode 步 | 新 token 读此前的全部缓存，再追加自己的 K/V | 读 96 MiB，写 24 KiB |
| 第 256 个 decode 步 | 缓存已经多了 255 个位置 | 读约 102 MiB，写 24 KiB |
| 256 步合计 | — | 共读约 24.7 GiB |

<!-- path:result -->

Prefill 只写了一次 96 MiB；256 个 decode 步读缓存的总量却约是它的 264 倍，而且每一步还要再读一遍模型权重。所以小 batch 解码时，瓶颈常常是“搬了多少字节”，而不是“做了多少次乘法”。

```python
def decode_kv_traffic(prompt_tokens, decode_steps, bytes_per_token):
    if min(prompt_tokens, decode_steps, bytes_per_token) < 0:
        raise ValueError("counts must be non-negative")
    written = prompt_tokens * bytes_per_token
    cached_positions = sum(prompt_tokens + step for step in range(decode_steps))
    return written, cached_positions * bytes_per_token

bytes_per_token = 2 * 24 * 4 * 64 * 2
written, read = decode_kv_traffic(4096, 256, bytes_per_token)
assert bytes_per_token == 24 * 2**10
assert written == 96 * 2**20
assert read == 1_081_216 * bytes_per_token
assert round(read / written) == 264
```

这只是逻辑上的字节账：没算权重读取、激活，也没算 kernel 实际怎样访存，更不是测出来的带宽。8 个请求一起 decode 时，每一步的权重读取可以由 8 个请求共用；没有共享前缀的话，KV cache 仍是每个请求各读各的。batch 变大时这本账为什么会变，就在这里。

不要把“减少理论 FLOPs”直接翻译成“延迟一定更低”。并行度、带宽和 kernel 实现都可能改变结果。至少记录 workload、输入输出长度、batch 和硬件，再比较测量值。

## 把结论拆成三栏 {#_2}

<!-- path:step -->

| 报告观察到什么 | 可以提出的解释 | 还缺什么证据 |
| --- | --- | --- |
| 换结构后分数更高 | 结构可能改善了学习 | 同数据、同预算的消融 |
| 新模型长文本表现更好 | 长上下文训练可能有效 | 排除数据和评估设置的变化 |
| 实测速度更快 | 更小缓存可能有帮助 | 分阶段 profiling，而不只报总耗时 |

不知道就写“不确定”，比把每个成绩都归因给最新组件更专业。最后合上报告，用 2 分钟讲清：它解决什么约束、关键改动在哪里、代价是什么、什么实验能推翻你的解释。

接着选一个家族练习：[Llama](llama.md) · [Qwen](qwen.md) · [DeepSeek](deepseek.md) · [Gemma](gemma.md)。
