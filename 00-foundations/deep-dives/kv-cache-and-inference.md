# KV cache：少算了什么，又多存了什么？

**中文** · [English](kv-cache-and-inference.en.md)

训练时，我们能翻开[小票上的下一行](training-step.md)核对答案。现在顾客真的在点单，模型得自己接着写。顾客输入了 `两杯 | 冰 | 拿铁`，屏幕上刚跳出「外带」这个建议。

## 「外带」已经显示，缓存里有它吗？ {#coffee-order}

先停在这一刻。屏幕上已经有四段文字，假设每段刚好是一个 token，模型还没把「外带」送回去算下一步。**缓存里有几个位置？**

<!-- widget:coffee-receipt -->

<details markdown="1">
<summary>把屏幕上显示的和模型算过的分开数</summary>

只有 **3 个位置**。模型读完「拿铁」，就能用这个位置的输出选出「外带」。选出一个词和把它读进去，是两步。

回想[多头注意力](../core/multi-head-attention.md)：新位置拿查询（query）去和前面的键（key）做比较，再按算出的比例取用值（value）。每层都可以把前面三个位置的键和值留下来。这些存好的 K 和 V 就是 **KV cache**。

再往下写时，只把「外带」送进去，为它算出新的 K 和 V。现在每层缓存才有 4 个位置。旧的三个位置不用重算，新位置仍要读它们。

</details>

**换你算一遍：** 从三个输入开始，连续生成两个 token。第二个刚选出来，还没送回去，缓存有几个位置？

<details markdown="1">
<summary>顺便算算，两轮到底少算了多少？</summary>

缓存有 **4 个位置**。如果每次都把整段文字重算一遍，两次前向分别处理 3 和 4 个位置，一共 7 个。有缓存时是 3 加 1，一共 4 个。少做的是三个旧位置的投影、前馈网络等计算。新位置还要读历史，不能凭 7 和 4 就断言速度快了多少。

</details>

到这里，可以把五篇串起来了：从杯数估等待时间，到把文字切成 token、用注意力读前文、拿小票给预测打分，再到一边生成一边复用旧结果。试着画出这张小票，标清**哪个位置在猜，哪个词是答案，哪个位置已经存进缓存**。想回顾其中一步，可以回到[从零学起的阅读清单](../../learn/start-small.md#keep-going)。

下面把这几个词换成字母，逐步算到显存。需要复习为什么只能看前文，可以先看 [Decoder-only](../core/decoder-only.md)。

## 先看 3 个输入 token

把「两杯、冰、拿铁」记作 `[A, B, C]`，「外带」记作 D。预填充（prefill）时，模型可以并行处理这三个位置，用 C 的输出预测 D。到了逐步生成的解码（decode）阶段，模型每次只接收上一步生成的那个 token。留意表里的 D：它在哪一行出现，又在哪一行才写进缓存？

| 阶段 | 本次送入的 token | 每层缓存结束时有哪些位置 | 用哪个输出做预测 |
| --- | --- | --- | --- |
| Prefill | A、B、C | A、B、C 的 K/V | C 的输出预测 D |
| 第 1 次 decode | D | A、B、C、D 的 K/V | D 的输出预测 E |
| 第 2 次 decode | E | A、B、C、D、E 的 K/V | E 的输出预测 F |

第一行结束时，我们已经知道下一个 token 是 D，缓存却只到 C。**知道 D 是什么，和算出 D 的 K/V，差了一次前向计算。** 写生成循环时可以在这里停一下：如果这时就把缓存长度记成 4，下一步很容易重复处理或漏掉一个位置。

## 旧位置为什么可以不变？

轮到 D 时，为什么可以只算 D？在标准的因果解码器里，A 只能看 A，B 只能看 A、B，C 最多看到 C。即使把 D 接在末尾，前三个位置也看不见它。在推理模式下，只要权重、位置编码和前缀不变，前三个位置在每一层的 K/V 就都能复用。

换成普通的双向编码器（bidirectional encoder）就不同了。C 现在也能读到 D，下一层收到的 C 就可能变了。[Transformers 的缓存说明](https://huggingface.co/docs/transformers/cache_explanation)里有对应的逐步示意。

在某一层，处理新位置 $t$ 时：

$$
\begin{aligned}
K_{\le t}&=[K_{<t};k_t],\\
V_{\le t}&=[V_{<t};v_t].
\end{aligned}
$$

$$
o_t=\operatorname{softmax}\left(\frac{q_tK_{\le t}^{\top}}{\sqrt{d_h}}\right)V_{\le t}.
$$

这里只有当前 Query $q_t$，但 Key 和 Value 包括全部可见历史。已经处理过的 Query 不参与新位置这行 attention，所以通常不用缓存它们。

这不是把答案缓存下来，也没有跳过当前 token 的 FFN 或其他层。**省掉的是旧位置的重复计算，付出的是保存各层 K/V 的空间。**

## 单步变便宜，不代表长上下文免费

单个 query head 在长度为 $t$ 的历史上，需要计算大约 $t$ 个匹配分数，attention 的这部分工作随 $t$ 增加。它不再为所有旧 query 重做整个 $t\times t$ 矩阵，但也不是每步固定成本。

从长度为 $P$ 的 prompt 开始，再处理 $N$ 个新 token，仅累计 query–key 匹配数量就约为：

$$
\sum_{j=1}^{N}(P+j)=NP+\frac{N(N+1)}2.
$$

把表里的数代进去：输入长度 $P=3$，之后送回模型的是 D 和 E，所以 $N=2$。D 要和 4 个位置算分数，E 要和 5 个位置算，一共 $4+5=9$ 次，正好是 $2\times3+2\times3/2$。F 虽然已经生成，却还没送回去，不该再加 6。

这里数的是每个头要做多少次匹配，没算 prefill、投影、前馈网络或硬件并行，也就不能直接换算成耗时。还有一笔账没算：为了省掉重算，每一层都要把这些位置的 K/V 留在显存里。

## 显存账可以自己算

对各层结构相同、未分片、没有窗口淘汰和缓存量化的 decoder，保存相同长度序列的 KV 大小为：

$$
M_{KV}=2\,B\,L\,T\,H_{KV}\,d_h\,b.
$$

| 符号 | 意思 |
| --- | --- |
| 2 | Key 和 Value 各一份 |
| $B$ | 同时缓存的序列数 |
| $L$ | 层数 |
| $T$ | 每条序列已缓存的长度 |
| $H_{KV}$ | 每层 KV head 数，不一定等于 Query head 数 |
| $d_h$ | 每个 head 的维度 |
| $b$ | 每个元素占几个字节 |

推理时，KV cache 每多存一个 token，要多占多少显存？假设有 32 层、32 个查询头、8 个 KV 头，每头 128 维，BF16 每个元素占 2 字节。键和值各存一份，每个 token 就是 2 × 32 × 8 × 128 × 2 = 131072 字节，也就是 128 KiB。缓存 8192 个 token 正好占 1 GiB。

```python
def kv_bytes(batch, layers, tokens, kv_heads, head_dim, bytes_per_value=2):
    return 2 * batch * layers * tokens * kv_heads * head_dim * bytes_per_value

one_sequence = kv_bytes(1, 32, 8192, 8, 128)
eight_sequences = kv_bytes(8, 32, 8192, 8, 128)
print(one_sequence / 2**30, eight_sequences / 2**30)
```

结果为 **1 GiB、8 GiB**。这是 KV 本体，不含模型权重、工作区、分配器余量。如果改为 32 个 KV heads，单条就变成 4 GiB。不同长度时应按每条的实际长度求和；预分配、padding、分片或复制又会改变实际占用。

## 权重放得下，为什么一接请求就 OOM？ {#inference-budget}

“7B 模型用 BF16，大约 14 GB，24 GiB 的卡应该够了吧？”只加载权重时可能够，但用户一来，KV、临时张量和 kernel 工作区也要占地方。输入越长、同时服务的人越多，差距就越明显。（只算权重时，70B 模型在各代 GPU 上要几张卡，见 [NVIDIA 各代 GPU 的算例](../../12-infra/nvidia-generations.md)。）

先列预算，不急着猜卡数。假设模型恰好有 70 亿个参数，全用 BF16；设备有 24 GiB 可见显存。为了方便计算，**假设**给运行时留 2 GiB，再保留 2 GiB 安全余量：

<figure class="worked-update worked-update--pairs">
<ol>
<li><small>权重</small><strong>约 13.04 GiB</strong><span>70 亿 × 2 bytes = 14 GB。GB 与 GiB 的换算要一致。</span></li>
<li><small>运行时预算</small><strong>2 GiB</strong><span>暂定给激活、工作区、图捕获等使用；真实值要测。</span></li>
<li><small>安全余量</small><strong>2 GiB</strong><span>不是一定已分配的张量，而是暂不承诺给请求的容量。</span></li>
<li><small>留给 KV</small><strong>约 6.96 GiB</strong><span>24 − 13.04 − 2 − 2。还要考虑分页和具体模型的状态布局。</span></li>
</ol>
<figcaption>这是一份假设预算，不是 7B 模型在某张显卡上的实测占用。</figcaption>
</figure>

若 KV 恰好采用前面的 32 层、8 个 KV heads 配置，每条缓存 8192 tokens 占 1 GiB，那么这个预算最多装 6 条这样的独立缓存，装不下 8 条。长度翻倍到 16384，单条变成 2 GiB，最多 3 条。这里的长度包括**已经送入模型的 prompt 和生成位置**，不能只按输入长度估算长回答。

<!-- widget:step-kv-budget -->

2 GiB 运行时占用只是算例参数。实际应在目标模型、batch、prefill chunk 和 graph 配置下测量；不能给所有模型套一个固定常数。量化权重也未必同时量化 KV，还可能多出 scales、zero-points 和未量化模块。[vLLM 的内存配置说明](https://docs.vllm.ai/en/latest/configuration/conserving_memory/)可作为部署时的检查入口。

**正好放下 20 条请求，下一步还能生成吗？** 把活动通知换成整本手册。这里换一台机器，扣除其他开销后，专门给 KV 留了 10 GiB。每条请求都已经缓存 4096 个位置，不共享前缀。

<!-- widget:event-case -->

模型有 32 层、32 个查询头、8 个 KV 头，头维度为 128，K 和 V 都用 BF16。每个位置占 $32\times2\times8\times128\times2=131072$ 字节，也就是 128 KiB。刚才那条 8 格的小请求只用了 1 MiB，整本手册却要 512 MiB。

假设每 16 个位置分一块。10 GiB 能放 5120 块，每条手册正好用 256 块。20 条同时在场，最后一块也用光了。**已经选出的词可以发出去，但下一次读回这个词时，KV 往哪儿写？**

若要求每条都能再写一格、也不允许抢占，就得给每条多留一整块。$\lfloor5120/257\rfloor=19$。这是一种保守的接入策略，不代表引擎一定提前分配。若改成 32 个 KV 头，每块大四倍，即使不留余量，也只能放 5 条。

### 不同长度、分页和共享前缀怎么算？ {#paged-budget}

前面的统一长度公式很方便，但服务里的请求通常不等长。先对每条缓存按块向上取整，再合计；块怎样映射、尾块为什么会空，见 [PagedAttention 的例子](attention-kernels.md)。假设每块 4 个 token，长度是 5、3、8：需要 2 + 1 + 2 = 5 块，也就是 20 个槽；实际只有 16 个位置，4 个槽空着。

<details markdown="1">
<summary>换几个长度，自己算 KV 占用（Python）</summary>

```python
def paged_kv_bytes(lengths, layers=32, kv_heads=8, head_dim=128,
                   bytes_per_value=2, block_tokens=16):
    lengths = list(lengths)
    dimensions = (layers, kv_heads, head_dim, bytes_per_value, block_tokens)
    if any(type(value) is not int or value < 1 for value in dimensions):
        raise ValueError("Dimensions must be positive integers")
    if any(type(length) is not int or length < 0 for length in lengths):
        raise ValueError("Lengths must be nonnegative integers")
    blocks = sum((length + block_tokens - 1) // block_tokens for length in lengths)
    per_token = 2 * layers * kv_heads * head_dim * bytes_per_value
    return blocks * block_tokens * per_token

kv_budget = 24 * 2**30 - 7_000_000_000 * 2 - 4 * 2**30
assert paged_kv_bytes([8192] * 6) <= kv_budget
assert paged_kv_bytes([8192] * 7) > kv_budget
assert paged_kv_bytes([16384] * 3) <= kv_budget
assert paged_kv_bytes([16384] * 4) > kv_budget
```

这个函数只算无共享、相同 full-attention 层的 KV，不是完整显存预测器。

</details>

共享以后要数**唯一物理块**，不能再直接加每个请求的逻辑长度。例如两条 8-token 缓存，块大小为 4，第一块共用、第二块各自独立：逻辑上是 16 个位置，物理上只需 3 块、12 个槽。若运行时另外保留了无人使用但可复用的旧前缀，这些也占池子，不能当作已经归还给系统。

Full attention 的缓存常随长度增长；sliding-window 层可以只保留窗口所需状态，混合模型则要按层类型分别记账。不能把统一的 $L\times T$ 公式直接套给所有模型。[Hybrid KV cache 的设计说明](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)专门处理这些差异。混合模型复用前缀还要有停在前缀末尾的状态快照，RL 采样里的问题见[混合模型的前缀缓存](hybrid-prefix-cache.md)。

### 多卡以后，不是所有东西都除以卡数 {#kv-per-rank}

先只看前面单条 1 GiB 的 KV，假设切分均匀，忽略通信 buffer：

| 放置方式 | 每个 rank 保存什么 | 这个例子的 KV |
| --- | --- | ---: |
| TP=2，8 个 KV heads 均分 | 每层的 4 个 KV heads | 每 rank 0.5 GiB |
| PP=2，32 层均分 | 16 层的全部 KV heads | 每 stage 0.5 GiB |
| DP=2，每副本各接一条请求 | 各自完整的 32 层、8 个 KV heads | 每副本 1 GiB，合计 2 GiB |

还有一个容易漏掉的情况：某个 MQA 模型只有 1 个 KV head，在采用 KV 复制的 TP=8 实现中，8 个 ranks 可能各留一份这个 head，而不是再把它切成八分之一。是否复制要看模型实现与 backend，不能只看 `tensor_parallel_size`。

这些数字只回答 KV 怎么放，不保证模型的权重、工作区也恰好同比例缩小。评估能不能部署，要检查**最紧张的那个 rank**，而不是把所有卡的剩余显存简单相加。

## MHA、GQA、MQA：共享哪一部分？

```text
MHA：Q1 → K1,V1    Q2 → K2,V2    Q3 → K3,V3    Q4 → K4,V4
GQA：Q1,Q2 → K1,V1              Q3,Q4 → K2,V2
MQA：Q1,Q2,Q3,Q4 → K1,V1
```

这是 4 个 Query heads 的示意图。GQA 和 MQA 减少的是 KV 组数；每个 Query head 仍有自己的查询和 attention 输出。缓存可以更小，但参数共享也改变了模型的表示方式，不能把已训练 MHA 模型随手删几个 KV heads，就假定效果不变。[GQA 论文](https://arxiv.org/abs/2305.13245)给出了从 MHA checkpoint 继续训练的方案与实验。

接着用前面的 32 个 Query heads 算：从 32 个 KV heads 改为 8 个，在层数、长度、head dimension 和 dtype 不变时，KV 本体剩 **8/32 = 1/4**，也就是缩小为原来的四分之一。不要把“缩小 4 倍”写成“剩下 4 倍”。这里减少的是缓存，不代表整个模型显存也下降 75%。

KV head 数是模型架构的选择，不必等于 GPU 数量；tensor parallel 怎么切分、是否复制，还会影响每卡占用。教学代码为了方便可能用 `repeat_interleave` 把共享 K/V 展开到 Query head 数，但这种显式复制本身并没有展示省显存。高效实现需要保留共享存储，并由算子处理分组访问。

## FlashAttention 和 PagedAttention 又在省什么？

两者常和 KV cache 一起出现，但省的不是同一样东西。FlashAttention 计算的还是同一个 attention，只是不把整张分数/概率矩阵写进显存再读回来；PagedAttention 按块管理多请求的 KV 存放，改善碎片和共享。两者都不缩小 K/V 本身，这部分要靠 GQA / MQA / MLA 这类架构改动。各自的算例和限制见 [FlashAttention 和 PagedAttention，分别省了什么？](attention-kernels.md)。

<span id="cache-checks"></span>

## 缓存打开后结果不一样，先查什么？

1. **位置**：第 4 个位置不能又从位置 0 开始。RoPE 的位置必须延续，而不是每次 decode 重置。缓存里 K/V 的 token 顺序也不能乱，每一层写入和读取的都要是同一组位置。
2. **Mask**：缓存有 3 个位置、新输入有 2 个位置时，attention 是 2 × 5，不是 2 × 2。第一个新位置不能看到第二个新位置。也不能从矩阵左上角直接画下三角，那会漏掉可读的历史；[这个平均值算例](../core/multi-head-attention.md#cached-causal-mask)把两种结果算给你看。
3. **前缀**：改了 system prompt、图片输入或 adapter，旧缓存不一定还能用。相同文字但不同模型权重也不算相同前缀。
4. **确定性**：先用 `eval()` 关掉模块的 dropout；如果直接调用 functional SDPA，还要显式传 `dropout_p=0.0`。比较 logits，再比较采样文本。两次随机采样不同，不能直接证明 cache 出错。
5. **生命周期**：请求结束要回收；批次重排时缓存与序列身份必须一起移动，不能把甲的历史接给乙。

最有用的测试不是“能生成一句话”，而是固定一段输入，把**完整前向**和**prefill 后逐步追加**在对应位置的 logits 做容差比较。本站 [decoder 测试](../code/test_model.py)已经有缓存等价性测试，可以接着看实现。

## 要验证优化有效，至少分开报这些

| 观察项 | 更接近什么问题 |
| --- | --- |
| 首 token 延迟（TTFT） | 用户等多久才开始看到回答，包括排队和 prefill |
| 逐 token 间隔（ITL） | 开始回答以后，输出是否流畅 |
| 吞吐量 | 系统一段时间能处理多少请求或 token |
| 峰值显存与最大并发 | 在给定长度下能同时服务多少人 |

固定模型、输入/输出长度分布、并发与硬件，再比较。短 prompt 的单请求实验不能替代长对话的并发测试。优化前先知道是在等计算、搬权重、读 KV，还是排队（batch 大小怎样改变这一点，见 [decode 的 roofline 算例](../../12-infra/performance.md#decode-batching)）；否则换了一个更酷的 kernel，也可能没有解决真正的瓶颈。

想回头看这些张量怎样产生，读[注意力](../core/multi-head-attention.md)；想算训练而非推理的内存，接着看 [LoRA 与 QLoRA](../../05-post-training/lora-and-qlora.md)。
