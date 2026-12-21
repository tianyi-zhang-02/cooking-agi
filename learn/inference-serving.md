# 推理部署复习路线

**中文** · [English](inference-serving.en.md)

「报名什么时候截止？」助手答对了：**周四 18 点**。可用户等了半天才看到「周四」，最后一个「点」又卡了一下。两次都慢，原因一样吗？

[跟着这条请求做六个小实验](../06-systems/runtime-reading/prefill-decode.md#event-case)。从第一个词算起，再让第二位用户也来问，看看谁要多等一轮。

## 三个词，要解码几次？ {#trace}

把通知和问题简写成六格，回答占三格。每格算一个 token，实际分词可能不同。

<div class="route-plain-tokens" markdown="1">

- 输入 1–6：`通知 / 周四 / 18 / 点 / 问题 / 答：`
- 输出 7–9：`周四 / 18 / 点`

</div>

从空缓存开始，按普通自回归生成（autoregressive generation），答完三个词就停。**刚显示的「周四」已经写进缓存了吗？**

<!-- widget:route-decode -->

<details markdown="1">
<summary>一共九格，为什么只存了八格？</summary>

<div class="compact-table" markdown="1">

| 这轮读入 | 新输出 | 已缓存 |
| --- | --- | --- |
| 六格输入 | 周四 | 6 |
| 周四 | 18 | 7 |
| 18 | 点 | 8 |

</div>

预填充（prefill）读完六格输入，就有了第一个词的概率分布。选出「周四」就能发给用户。此时缓存里只有通知里的那个「周四」，新生成的还没存进去。

下一轮解码（decode）把刚生成的「周四」读回来，才会把它的键和值写进 KV 缓存（KV cache）。同一次计算还给出了下一个词「18」的分布。

所以是一次预填充加**两次解码**。最后的「点」只被选出来，没有被读回去。如果必须等模型再生成一个结束符（EOS），就要把「点」也送进去，多跑一次解码，缓存增到 9 格。

</details>

[逐步看首个词怎么出来](../06-systems/runtime-reading/prefill-decode.md#token-trace) · [换个输入再算一遍](self-check.md#practice-note-d24759ce7a0b2fcb)

## 给这条请求留多少显存？ {#memory}

按答完就停的情况，缓存里有 8 格。假设模型有 32 层、32 个查询头、8 个 KV 头，每个头 128 维。K 和 V 都用 BF16，每个数 2 字节。只算保留的 KV 数据，不算权重和临时空间。

先写个函数算这条请求占多少显存。再把短通知换成整本活动手册：**每条请求都缓存了 4096 格，专门留给 KV 的 10 GiB 最多能放几条？**

<details markdown="1">
<summary>该乘 32 个头，还是 8 个头？</summary>

这里用分组查询注意力（GQA），每四个查询头共用一组 K 和 V。缓存只存实际的 KV 头，所以乘 8。每个位置跨所有层占：

32 层 × 2 份（K、V）× 8 个头 × 128 维 × 2 字节 = **131,072 字节，也就是 128 KiB**。

```python
def kv_bytes(positions, kv_heads=8):
    layers, head_dim, bytes_per_value = 32, 128, 2
    return positions * layers * 2 * kv_heads * head_dim * bytes_per_value

budget = 10 * 1024**3
print(kv_bytes(8) // 1024**2)
print(budget // kv_bytes(4096))
print(budget // kv_bytes(4096, kv_heads=32))
```

8 格是 **1 MiB**。4096 格是 512 MiB，10 GiB 理想情况下能放 **20 条**。如果改用 32 个独立 KV 头的多头注意力（MHA），每条变成 2 GiB，只能放 **5 条**。

这算的是当前占用。假设各请求不共享前缀，20 条把预算用满，下一轮解码连一个新位置都没处放。接新请求时还得给后续输出和没填满的缓存块留余量。

</details>

[看 KV 缓存图解](../00-foundations/deep-dives/kv-cache-and-inference.md#3-token) · [算一次服务容量](../15-ai-infrastructure-and-distributed-systems/serving-system.md#memory) · [自测缓存时机](self-check.md#practice-note-104578e73bab6ed8)

## 第二个人来了，先算谁的？ {#scheduling}

回到短通知。A 已经看到「周四」，还差两次解码。B 这时也来问，输入有六格，暂时不复用缓存。

从现在起，每轮最多读 4 格。B 的输入可以分几轮读完，这叫分块预填充（chunked prefill）。A 每轮最多读一格。试试两种排法：每轮先给 A 留一格，或者先尽量读 B 的输入，剩下的再给 A。

**让 A 等一轮，B 就能更早看到第一个词吗？** 先算六格，再把 B 缩短到四格试试。

<!-- widget:route-schedule -->

<details markdown="1">
<summary>把两种排法逐轮写出来</summary>

每格写的是这一轮 A 和 B 各读几个位置。B 有六格输入。只追踪到 A 答完、B 出首词，不计 B 之后的解码。

<div class="compact-table" markdown="1">

| 轮次 | 先留给 A | 优先填 B |
| --- | --- | --- |
| 1 | A 1，B 3 | A 0，B 4 |
| 2 | A 1，B 3 | A 1，B 2 |
| 3 | A 已结束 | A 再读 1 |

</div>

B 分两轮读，3 + 3 和 4 + 2 都得等到第 2 轮才出首词。区别在 A：左边第 1 轮就能接着说「18」，右边得等到第 2 轮。每轮都能重新安排哪些请求一起算，这就是连续批处理（continuous batching）。

**如果 B 只有四格**，先算 B 就能在第 1 轮出首词；给 A 留一格，B 就要等到第 2 轮。此时才真的要在「让新人早点看到回答」和「别打断正在读的人」之间做选择。每轮耗时可能不同，算完轮数还要看实测时间。

</details>

[看调度器怎么分配预算](../06-systems/llm-serving.md#token-budget) · [算算长输入第几轮出词](self-check.md#practice-note-35de407992e18a0f)

## 同一份通知能少读几格？ {#prefix}

再看 B 原来的六格输入。前四格和 A 一样，都是 `通知 / 周四 / 18 / 点`，从第 5 格起问题不同。两人用同一个模型，分词和缓存配置相同，A 的前缀还在显存里。把[刚才算过的缓存](#memory)按每两格一块来分，只复用完整块。

重排刚才的第 1 轮。**能不能既让 A 继续说，又让 B 看到首词？** 如果 B 的通知改到周三，后面的「18 点」还能沿用吗？

<details markdown="1">
<summary>两块都命中，和一块都没命中</summary>

前缀缓存（prefix caching）命中两块，省下四格预填充。B 只剩两格，加上 A 要读的一格，共占 3 格，没超过预算 4。**第 1 轮，A 能拿到「18」，B 也能拿到首词。** 回到[刚才的排班表](#scheduling)，把 B 待读的位置调到 2 就是这种情况。

换成周三，第 2 格变了，只有第 1 格相同，连第一块都凑不齐。后面虽然还是「18 点」，深层的表示却可能已经受到了日期的影响，不能跳过不同的部分单独复用后缀。

如果 B 这时取消，先停止调度它，释放它对缓存块的引用。A 还在用的共享块不能跟着删。同一份通知反复测很容易命中缓存，压测时要把冷缓存和热缓存分开看。

</details>

[对照两种引擎的前缀复用](../06-systems/inference-frameworks.md#prefix) · [追踪取消后的资源回收](../06-systems/llm-serving.md#request-lifecycle)

## 用户等的时间花在哪儿？ {#latency}

现在看 A 的一段服务端日志。先忽略网络和手机界面的缓冲。

<div class="compact-table" markdown="1">

| 到达后 | 发生了什么 | 距上一步 |
| --- | --- | --- |
| 0 ms | 请求到达 | — |
| 80 ms | 开始预填充 | 80 ms |
| 140 ms | 发出「周四」 | 60 ms |
| 160 ms | 发出「18」 | 20 ms |
| 200 ms | 发出「点」 | 40 ms |

</div>

算出首个 token 延迟（TTFT）、两段输出间隔（ITL）和总耗时。**如果把预填充的 60 ms 缩短一半，首词的等待时间也能减半吗？**

<details markdown="1">
<summary>哪 80 ms 完全没变？</summary>

首词等了 **140 ms**，其中排队 80 ms，开始处理到发出首词 60 ms。后两段间隔是 20 和 40 ms，平均 30 ms。总耗时是 140 + 20 + 40 = **200 ms**。只看平均值，会漏掉「点」之前那次更长的停顿。

排队时间不变，首词会在 80 + 30 = **110 ms** 出来，只提前 30 ms。要查为什么排队，先对照同一输入在低负载和高负载下等了多久。要查后半句为什么卡，看那一轮有没有插入长预填充、批次有没有突然变大。单凭这五个时间点还断定不了原因。

如果服务端按时发出，手机却一次跳出整句，再记录客户端实际收到和画出每个片段的时间。两边对照，才能看出中间有没有缓冲。

</details>

[看延迟排查示例](../06-systems/llm-serving.md#latency-diagnosis) · [在模拟器里看指标](../15-ai-infrastructure-and-distributed-systems/serving-bench.md#metrics) · [练一次耗时估算](self-check.md#practice-note-eac9af3810165227)

## 吞吐更高，值得上线吗？ {#benchmark}

用同一批 100 条请求、同样的到达时间，给两套配置各压测 10 秒。约定答案正确、首词不超过 150 ms、**每一段**输出间隔都不超过 50 ms，才算达标。刚才 A 的回答就能过。

<div class="compact-table" markdown="1">

| 10 秒内 | 旧版 | 新版 |
| --- | --- | --- |
| 完成 | 94 | 98 |
| 其中达标 | 88 | 80 |

</div>

哪套每秒完成的请求更多？哪套每秒让更多人拿到合格回答？如果换成比较 vLLM 和 SGLang，怎样让结果可信？

<details markdown="1">
<summary>为什么多做完 4 条，反而少了 8 条达标？</summary>

旧版有 6 条没做完，另有 6 条做完却没达标。新版只剩 2 条没做完，但做完没达标的从 6 条涨到了 18 条。光看完成数看不到这 12 条的差距。

吞吐从 9.4 提到 9.8 条/秒，达标吞吐（goodput）却从 **8.8 降到 8.0 条/秒**。达标率以全部 100 条请求为分母，分别是 88% 和 80%。按这个服务目标，先不全量切换。

比较引擎时，固定硬件、模型权重和精度，复用同一批请求的到达时间、输入、采样设置和输出上限。记录实际输出长度，分开测冷缓存和热缓存，再按长短请求拆开看首词、输出间隔、超时和错误。多回放几轮，别用这组练习数字给引擎排名。

如果新版只在长通知混进来时掉分，可以只调预填充分块大小重测。达标吞吐稳定改善、长短请求都没明显退步，再小流量试，提前约好超时或错误升到什么程度就切回去。

</details>

[看引擎对照实验](../06-systems/inference-frameworks.md#benchmark) · [自己跑一轮调度模拟](../15-ai-infrastructure-and-distributed-systems/serving-bench.md#run)

**合上答案讲一遍：** 第一个词怎么出来？B 来了以后，A 为什么会停一下？你改了哪一处，又怎样[用压测验证](#benchmark)用户真的少等了？

如果回答很快，却把周四说成了周五，沿着[大模型复习路线](llm-interview.md)查查日期是在哪一步弄错的。
