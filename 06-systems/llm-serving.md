# 一次 LLM 请求，怎样变成屏幕上的回答？

**中文** · [English](llm-serving.en.md)

> 最近审阅：2026-10 · 前置：[键值缓存（KV cache）](../00-foundations/deep-dives/kv-cache-and-inference.md)

礼拜天下半日（下午），去弄堂口那家咖啡店买一杯拿铁。小票上印着下单时间 14:02:00。咖啡师做一杯只要 60 秒，可咖啡递到你手里，已经是 14:04:36，从下单算起整整 156 秒。**多出来的 96 秒，花在哪儿了？**

![咖啡店柜台：收银台、排着的两杯咖啡（你这杯在最后）、咖啡机、取餐台；下面一条时间条，从下单 14:02:00 到拿到 14:04:36：收银 6 秒、排队 80 秒、做咖啡 60 秒、递到手 10 秒](assets/scene-coffee-wait.svg)

收银员把单子敲进收银机，用了 6 秒。前面还有两杯，你这杯排了 80 秒，才轮到咖啡师动手。做好以后叫号、递到你手里，又是 10 秒。6 + 80 + 10，正好 96 秒；真正在做咖啡的，只有中间那 60 秒。

一次 LLM 请求也是这样。同一个模型，单独跑很快，接到网站上却让人等。假设引擎从开始处理输入到选出第一个词元（token）只用了 60 ms，客户端却等了 156 ms 才收到它。多出来的 96 ms 花在哪儿了？

这里只看普通自回归生成。推测解码、混合状态模型和跨机器缓存还有别的执行路径。

## 先看谁在做什么 {#request-map}

<!-- path:step -->

<figure class="worked-update">
<ol>
<li><small>01 · API server</small><strong>接收与整理输入</strong><span>检查请求，套用对话模板，把文本和图片等输入整理成模型能处理的形式。</span></li>
<li><small>02 · Engine / scheduler</small><strong>决定这一轮算谁</strong><span>维护队列，检查缓存和 token 预算，安排各请求本轮要计算的位置。</span></li>
<li><small>03 · Worker → output</small><strong>计算，再返回结果</strong><span>模型计算与采样得到 token；输出端逐步拼成文本，处理停止与清理。</span></li>
</ol>
<figcaption>还没生成完的请求会回到下一轮调度。多个请求交错前进，不是一个回答写完了，才轮到下一个。</figcaption>
</figure>

vLLM V1 将 API 服务、引擎核心和 GPU worker 的职责分开：引擎管调度和 KV，worker 执行模型。具体进程数取决于部署方式，图里的 3 类工作不是“固定只开 3 个进程”。可对照[官方架构说明](https://docs.vllm.ai/en/latest/design/arch_overview/)与 [v0.31.0 的 V1 进程架构章节](https://docs.vllm.ai/en/v0.31.0/design/arch_overview/#v1-process-architecture)；这里引用版本化文档来辨认职责，不改变文末固定的源码版本。

## 跟着一个短请求走 {#request-trace}

<!-- path:step -->

把这条请求记作 R。整理好的输入是 `[A, B, C]`，回答只有 `[D, E]`，每个字母代表一个 token。假设没有可复用的前缀，D、E 分开发送，收到 E 就算完成。

下表沿用[模型服务时间线](../15-ai-infrastructure-and-distributed-systems/serving-system.md#timeline)里的示例数字，从客户端发出请求开始计时，忽略上行耗时。

| 时刻 | R 走到哪一步了？ | 容易混淆的地方 |
| --- | --- | --- |
| 0–6 ms | 入口校验参数和长度，套用对话模板 | 角色和分隔符也占位置，不能按可见字数算 token |
| 6 ms | 登记请求标识和采样参数，入队等资源 | 收到 HTTP 请求时，GPU 还没开始算 R |
| 86 ms | 轮到 R。调度器检查前缀缓存，为未计算的位置分配 KV 槽和本轮预算 | 即使命中，也未必能免去排队或全部计算 |
| 146 ms | 预填充（prefill）处理完 A、B、C，用 C 位置的输出采样出 D | 此时有 A、B、C 的 K/V，还没有 D 的 |
| 156 ms | 客户端收到 D | 引擎不必等客户端收到 D 才能继续 |
| 176 ms | 客户端收到 E，回答结束 | 两次到达相隔 20 ms，不代表 GPU 算了 20 ms |

<!-- path:result -->

R 光排队就等了 `86 − 6 = 80 ms`。加上入口处理的 6 ms 和 D 从选出到送达的 10 ms，正好是那 96 ms。

> 咖啡店的类比只管这一本时间账：做的 60 秒，等的 96 秒。店里的咖啡师一杯做完再做下一杯；引擎每一轮把很多请求放在一起算，没写完的回答回到下一轮再排。而且拿到第一个 token，回答才刚开了个头，后面的 token 还要一轮一轮地来。

E 是怎么来的？下一轮解码（decode）把 D 送回模型，算出 D 的 K/V，再从 D 位置的输出采样 E。缓存里没有预先写好的答案。到 E 就停的话，连 E 的 K/V 都不用算。

所以 D 和 E 都经过采样。每选一个 token，都要按采样规则处理模型输出的分数（logits）。如果预填充分块进行，第一块只算到 B，就还没有 C 位置的分数，通常也就不能开始回答。

如果 D 和 E 合起来才编码一个字符，光有 D 就还显示不出这个字。输出端要把 token 拼成文本，还得检查可能跨几次输出的停止字符串，必要时先缓冲，结束时清理请求状态。一次网络消息未必对应一个 token。可以对照固定版本的 [`AsyncLLM.generate`](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/async_llm.py) 和[输出处理器](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/output_processor.py)。

## 长请求来了，正在输出的人怎么办？ {#token-budget}

<!-- path:step -->

刚选出 D，又来了一条请求，输入有 10 个 token。要等这 10 个位置都算完，才能接着生成 E 吗？

这次让 R 在 E 之后继续生成。假设 R 和另一条正在输出的请求都还要解码至少 3 轮。每轮最多算 6 个输入位置，先给这两条请求各 1 个，还剩 `6 − 2 = 4` 个位置给新输入。第一轮分给 R 的位置正好用来算 D。

| 轮次 | 2 个老请求 | 新输入本轮处理 | 新输入还剩 |
| --- | ---: | ---: | ---: |
| 1 | 2 tokens | 4 tokens | 6 |
| 2 | 2 tokens | 4 tokens | 2 |
| 3 | 2 tokens | 2 tokens | 0 |

第一轮结束时，引擎就能为 R 采样 E，新输入却还有 6 个位置没算。老请求每轮都能往下走，新请求要到第 3 轮完成预填充才有机会给出首个 token。把预算改成 12，`2 + 10` 刚好一轮算完。新请求少等两轮，第一轮却可能变长，让等着看 E 的人多等一会儿。

表中一轮指一次模型前向计算。即使 CPU [提前安排下一轮](#source-route)，GPU 这一轮仍只处理表里分到的位置。轮数换不成固定的毫秒数：预填充和解码各算一个位置，成本可能不同，实际耗时还受 KV 容量、批次（batch）形状、优先级和计算内核影响。为什么解码批次变大后会从带宽受限走向算力受限，见[性能：解码的批处理](../12-infra/performance.md#decode-batching)。

<!-- widget:step-chunked-prefill -->

<details markdown="1">
<summary>用一个小函数核对分块数</summary>

```python
def prefill_chunks(prompt_tokens, decode_tokens, token_budget):
    if any(type(value) is not int for value in
           (prompt_tokens, decode_tokens, token_budget)):
        raise ValueError("Token counts must be integers")
    if prompt_tokens < 0 or not 0 <= decode_tokens <= token_budget or token_budget < 1:
        raise ValueError("Invalid token budget")
    remaining_budget = token_budget - decode_tokens
    if prompt_tokens and remaining_budget <= 0:
        raise ValueError("No capacity left for prefill in this toy schedule")
    chunks = []
    while prompt_tokens:
        scheduled = min(prompt_tokens, remaining_budget)
        chunks.append(scheduled)
        prompt_tokens -= scheduled
    return chunks

assert prefill_chunks(10, 2, 6) == [4, 4, 2]
assert prefill_chunks(10, 2, 12) == [10]
```

它只验证固定解码占用下的预算分配，不模拟 vLLM 的调度器，也不模拟请求完成、抢占或抢占后的重算。

</details>

[vLLM 的调优文档](https://docs.vllm.ai/en/latest/configuration/optimization/)讨论了分块预填充对首 token 延迟（TTFT）和相邻 token 输出间隔（ITL）的影响。但本文固定版本的 [V1 调度器](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/core/sched/scheduler.py)并不是维护两套完全独立的“预填充阶段 / 解码阶段”：它会追踪请求有多少位置已经计算，再分配本轮计算量。上面的表是理解预算的简化模型，不是源码逐步复刻。

**排在前面的人只多一个，新来的人为什么要多等一轮？** 回到短通知。B 的六格输入还没读，每轮只有四个位置可用，暂时不复用前缀。A 已经看到「周四」，再读回两个词就能答完。假如还有一位用户 C，也只差两次解码呢？

<!-- widget:event-case -->

每轮先给每条还在输出的请求留一格。有 A 时，B 分到 3 + 3。再来一个 C，B 就只能分到 2 + 2 + 2，直到第三轮才看到第一个词。第三轮 A 和 C 都结束了，B 只差两格，另两格可以让给别的请求。

如果两条老请求一直不结束，算 $\lceil 6/(4-2)\rceil=3$ 也能得到答案。但这里它们第二轮就结束了。把 B 换成八格，实际是 **2 + 2 + 4**，仍然只用三轮，套固定预算公式却会算成四轮。连续批处理（continuous batching）每轮都得重新看谁还在。

## 点了停止，后台也要真正停下来 {#request-lifecycle}

<!-- path:optional -->

如果 R 最多生成 50 个 token，用户看到第 5 个就关了页面，下一轮还要给 R 留那 1 个位置吗？继续算下去，最多还要生成 45 个没人看的 token，既占 GPU 时间，也占 KV 容量。

清理要覆盖正常结束和取消：停止接收该请求的后续输出，通知引擎，不再安排新计算，释放它持有的缓存引用。已经发出的 GPU 工作不一定能在任意位置立即打断，因此“取消成功”还要明确指的是哪一步已经完成。固定版本的 [`generate` 取消处理](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/async_llm.py#L763)会向引擎发起中止请求；[引擎的单步循环](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/core.py#L647)也处理执行期间收到的取消。

释放引用不等于把显存还给操作系统。共享前缀可能仍被别的请求使用；没人使用的缓存也可能留在预分配池里，等待复用或被覆盖。想看这部分，接着读[缓存生命周期](../00-foundations/deep-dives/attention-kernels.md#cache-lifecycle)。

## 是首个 token 来得晚，还是后面的跟不上？ {#latency-diagnosis}

<!-- path:step -->

<!-- path:result -->

回到只输出 D、E 的那次请求。按客户端的时钟，首 token 延迟（TTFT）是 `156 − 0 = 156 ms`，相邻 token 到达间隔（ITL）是 `176 − 156 = 20 ms`。假如只把排队从 80 ms 缩到 20 ms，D 和 E 就分别在 96 ms 和 116 ms 到达。回答的开头和结尾都提前了 60 ms，输出节奏却没变。

要查清是哪一段变慢，给同一条请求记下输入处理、排队、首次计算和输出传输的起止时刻。实际流水线可能重叠；端到端 P95 要从每条请求的总耗时算，不能把各段的均值或 P95 相加。

| 你观察到什么 | 先查哪里 | 一个容易选错的优化 |
| --- | --- | --- |
| 并发一高，首 token 就等得更久 | 到达率、队列、KV 容量、抢占 | 没查排队就换分词器 |
| 首个 token 不慢，但输出一顿一顿 | 输出间隔的分布、长输入的预填充混入、同步和网络缓冲 | 只报整体 tokens/s |
| 相似输入还是慢 | 实际 token 前缀、适配器、缓存副本与命中量 | 把文字相似度当缓存命中 |
| GPU 利用率低，CPU 很忙 | 输入处理、调度、序列化和多模态预处理 | 继续增加 GPU，却不看 CPU 队列 |
| 取消后容量迟迟不恢复 | 按请求标识追踪终止路径与缓存引用 | 只关闭前端连接 |

还要分清负载怎么来的。固定并发压测里，一个请求完成才补下一个；模型越慢，新请求进入得也越慢。固定到达率则可能持续积压。两种测法都能用，但不能把它们的尾延迟直接横比。至少记录输入 / 输出长度、到达方式、冷 / 热缓存、硬件与版本，并单列失败和超时。

### 小算例：多等一会儿凑批，谁受益？ {#batching-wait}

时刻 0，R 到达一个空闲的执行器。时刻 1、2、3 又各来一个请求。这次不分 token，把每个请求当作一整段计算。假设单独处理一个请求耗时 4，一批处理 4 个耗时 6，批次不能重叠，其他开销忽略。时间单位任取，数字不是实测结果。

| 安排方式 | 计算时段 | 4 个请求各自的完成时刻 | 第一个请求从到达到完成 |
| --- | --- | --- | --- |
| 按到达顺序，空闲就处理一个 | 0–4、4–8、8–12、12–16 | 4、8、12、16 | 排队 0 + 计算 4 = 4 |
| 等 4 个都到齐，再一起处理 | 3–9 | 9、9、9、9 | 排队 3 + 计算 6 = 9 |

R 的总延迟多了 5，其中 3 花在排队上，另外 `6 − 4 = 2` 花在计算上。最后到的请求正相反：原本要排到时刻 12，现在一到就能算。它的总延迟从 `16 − 3 = 13` 缩短到 `9 − 3 = 6`。

从时刻 0 算到全部完成，每单位时间完成的请求数从 `4 / 16 = 0.25` 增至 `4 / 9 ≈ 0.44`。分母用 9 而不用 6，因为等齐这一批的 3 个时间单位也得算。这个窗口内的吞吐提高了，最先到的 R 却更晚完成。

这里算的不是稳态吞吐，也不是首 token 延迟。真实服务不必总等满一批：连续批处理（continuous batching）可以在迭代边界换入新请求，不必等整批回答都结束，见文末课程。要是 R 到达时前面已经排了 200 个请求，[还来得及回答吗？](../15-ai-infrastructure-and-distributed-systems/queues-and-failures.md#queue)

## 有了这张图，再选部署方式 {#serving-choices}

<!-- path:optional -->

模型能装进一张卡，不代表这张卡能满足目标并发。[完整显存账](../00-foundations/deep-dives/kv-cache-and-inference.md#inference-budget)要把权重、键值缓存和运行时余量一起算。需要扩容时，先问自己缺的是哪一种资源。多开独立副本、张量并行（TP）、流水线并行（PP）、预填充 / 解码分离各解决什么、要付出什么，以及同样 8 张卡怎样算权重账，见 [vLLM 与 SGLang：多张 GPU 的拼法](inference-frameworks.md#deployment-map)；副本在集群里怎样调度和扩容，见 [Kubernetes 与 GPU 集群](../12-infra/kubernetes.md)。

这里不是框架排行榜。先选一种能跑通的简单部署，在代表性请求上测清质量、成本和延迟，再决定多加一层系统复杂度是否值得。[并行原理](distributed-training.md)可以解释拆分方式；推理的容量和服务指标仍要单独验证。入口、副本路由、扩缩容和发布这些引擎之外的层，见[从请求到 GPU：拆开一个模型服务](../15-ai-infrastructure-and-distributed-systems/serving-system.md)。

## 源码从哪里读？ {#source-route}

<!-- path:optional -->

可以先带着两个问题读 [Stanford CS336 第 10 讲](https://github.com/stanford-cs336/lectures/blob/main/lecture_10.py)：

- `throughput_and_latency()`：看批次大小与延迟的取舍；其带宽模型忽略开销并假设理想重叠，不是线上延迟预测。
- `continuous_batching()`：看请求怎样在迭代边界加入批次；对照上面的预算表，但不要把课程示意当成具体版本的调度代码。

再进入实现。本篇核对 vLLM `10cc2f6`，链接固定到完整提交，避免 `main` 更新后与说明不符。先读 [API 的补全请求入口](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/entrypoints/openai/completion/serving.py)，再跟 `AsyncLLM.generate` → `EngineCore.step` → `Scheduler.schedule` → 执行进程计算 / 采样 → 输出处理器。对话和推测解码会有分支，并非所有请求都经过完全相同的函数调用链。

异步调度在这一提交的兼容配置下默认开启（`AsyncScheduler` 继承 `Scheduler`）。CPU 排下一轮时，GPU 还在跑上一轮，因此执行轨迹里的两步可以重叠。某些池化模型、执行器或推测解码配置会关闭异步调度，阅读源码时还要检查这些条件，不能只看默认开关。

本站只运行预算算例和文档检查，没有启动这一版本的完整推理服务，也没有测出某个框架更快。要复现性能，还需要固定模型、硬件、引擎配置和请求回放。
