# 请求一多，为什么有的人一直等？

**中文** · [English](serving-bench.en.md)

一个用户发来长文档，另一个只问一句话。两人都觉得“模型很慢”，但慢的原因可能不同：还没开始处理、输入太长，或者答案已经在生成，只是每个 token 之间停得久。

这个项目做一个**可以逐轮查看的调度器实验**，比较串行处理和分块 prefill，再加入取消、超时与容量限制。它不运行 GPU，也不是 vLLM 的复刻。我们先看明白排队与预算怎样互相影响，再去测真实服务。

需要 Python、列表和状态机概念。先看[系统位置](#flow)，再[运行默认实验](#run)，最后看[怎样接真实框架](#real-stack)。代码：[serving_queue.py](../learn/assets/model-labs/serving_queue.py)。

## 调度器在整个服务的哪里？ {#flow}

<!-- path:step -->

<figure class="model-flow" lang="zh">
<ol>
<li><span class="model-flow__step">进入服务</span><strong>请求 → 队列</strong><p>记录请求 ID、到达时间与 deadline；检查当前是否有空位、容量是否够用。</p><code>waiting → active / rejected</code></li>
<li><span class="model-flow__step">每轮调度</span><strong>预算 → prefill / decode</strong><p>先处理取消与超时，再给 decode 分预算，剩余部分用来处理输入。</p><code>active → prefill / decode</code></li>
<li><span class="model-flow__step">交付与清理</span><strong>输出 → 释放容量</strong><p>记录首 token 和完成时间。完成、取消、超时后都释放预留，让后续请求进入。</p><code>completed / cancelled / expired</code></li>
</ol>
<figcaption>调度循环会反复执行。真实服务还包括鉴权、模型执行和流式连接；这个实验只推进请求状态与计数，不运行模型。</figcaption>
</figure>

| 环节 | 本实验做什么 | 真实服务还需要什么 |
| --- | --- | --- |
| 请求入口 | 读取到达时间和输入、输出长度 | HTTP、鉴权、tokenizer、请求大小限制 |
| 准入 | 检查活跃数与预留容量 | 队列上限、租户配额、过载拒绝 |
| 调度 | 按规则分配一轮 token 预算 | 公平性、优先级、prefix 命中与抢占 |
| 执行 | 只推进计数器 | 真正的 forward、kernel、通信 |
| 结束 | 取消、超时、完成后释放预留 | 断连传播、worker 确认与资源清理 |
| 观测 | 保存逐轮日志与每请求延迟 | 客户端及服务端时间戳、追踪与告警 |

这里只实现中间的一个可解释模型。不能因为程序里叫 `decode`，就认为已经测到了 H200 的 decode 性能。

## 先说清实验里的“时间” {#model}

<!-- path:step -->

把一轮叫作一个 **tick**。每轮一共有 4 个 token-unit。串行版一条请求独占预算，能一次处理 4 个 prefill token。分块版先给每条正在 decode 的请求 1 个单位，再把剩余预算分给 prefill，每条最多 2 个。这里同时改变了并发数和分块大小。

为便于推演，我们假定 prefill 和 decode 的一个 token 都花一个单位。真实 GPU 上它们的成本不相同，batch 的代价也不线性，所以 **tick 不能换算成毫秒，结果不能当框架性能排名**。

本例还做了两个简化：

- 到达后按 `arrival, id` 排队；同一时刻用 ID 固定顺序。不是生产环境的公平调度规则。
- 准入时一次预留 `prompt_tokens + output_tokens`，直到结束才释放。这是保守的容量模型，不是 PagedAttention 的真实 block 分配。

prefill 在某轮末完成后，下一轮才生成首 token。真实引擎可以从最后一次 prefill 的 logits 采样首 token；因此本实验的绝对 TTFT 不直接对应实现细节。

## 运行默认请求 {#run}

<!-- path:step -->

[下载实验文件](../learn/assets/model-labs.zip)，解压后在该文件夹运行：

```bash
python3 run_lab.py serving --output /tmp/serving-01
```

| 请求 | 到达 tick | 输入 / 输出 token | 额外条件 |
| --- | --- | --- | --- |
| long | 0 | 12 / 4 | 长输入 |
| short-a | 1 | 2 / 2 | 短输入 |
| short-b | 2 | 2 / 2 | 稍晚到达 |
| cancel | 1 | 6 / 4 | tick 4 取消 |

串行版同时只处理一条；分块版最多 3 条活跃请求，KV 预留容量为 32。两种方案使用同一组输入。输出有 `report.json`，以及 `serial-trace.jsonl`、`chunked-trace.jsonl`。

本地运行得到：

| 请求 | 串行 TTFT / 总延迟 | 分块 TTFT / 总延迟 |
| --- | --- | --- |
| long | 4 / 7 ticks | 7 / 10 ticks |
| short-a | 8 / 9 ticks | 5 / 6 ticks |
| short-b | 10 / 11 ticks | 6 / 7 ticks |
| cancel | 未输出，3 ticks 后取消 | 未输出，3 ticks 后取消 |

拿 `long` 验算。串行时，12 个输入分 3 轮读完，第 4 轮输出第一个 token，第 7 轮输出第四个。分块时每轮只读 2 个，6 轮才读完，所以是 7 和 10。这里按到达后经历的轮数计时，不是从 0 开始的 tick 编号。

**短请求更快，长请求反而更慢。** 这才是需要解释的取舍，不是一句“开启 batching，所有请求都加速”。分块版还提前处理了最终被取消的输入，做了没交付结果的工作。是否值得，取决于流量和服务目标。

## 一轮里究竟发生了什么？ {#trace}

<!-- path:step -->

分块策略在每个 tick 的顺序如下：

1. 处理已到达请求的取消与 deadline，释放对应预留。
2. 从等待队列接入能放得下的请求；不让一条永远放不下的请求堵住后面所有人。
3. 给已经完成 prefill 的活跃请求各生成一个 token。
4. 用剩余预算处理 prefill，每条不超过 chunk。
5. 记录动作；本轮完成的请求在下一轮准入前不再占容量。

默认情况下，tick 4 取消释放空间，short-b 才能进入。可以在 trace 里找到它的 `admit`，以及 cancel 此后不再出现任何 `prefill` 或 `decode`。

如果只是从网页上删掉“正在生成”，worker 还在算，就没有真正取消。真实系统需要让 request ID 沿入口、调度和执行链路传播；否则你可能在为用户已经离开的请求付费。

## 指标别只留成功请求的平均数 {#metrics}

<!-- path:step -->

本例的 TTFT 从**请求到达**算到首 token，而不是从入队后终于被选中才开始计时。报告保留各请求的 arrival、admitted、first_token、finished，方便区分排队和处理。

| 指标 | 回答什么 | 容易误读在哪里 |
| --- | --- | --- |
| TTFT | 多久看到第一个 token | 忽略排队会显得异常好看 |
| 完成请求的总延迟 | 多久拿到完整输出 | 输出长度不同，不能直接横比 |
| 完成 / 取消 / 超时 / 拒绝数量 | 服务交付了多少请求 | 只统计成功的，会隐藏失败 |
| 预留容量峰值 | 哪个限制在挡新请求 | 本例是 token 数，不是显存字节 |
| 每轮 prefill / decode 动作 | 预算花在哪里 | 不是 GPU 利用率或 SM occupancy |

两版默认都只完成 3/4 请求，其余是主动取消。报告中的 p95 只对完成请求计算，采用 nearest-rank；**三条完成请求的 p95 就是最大值**，没有可靠估计生产尾延迟的意义。先看逐条结果，再拿更多样本估计分位数。

真实服务还要看 token 间隔、客户端连接开销与端到端错误。[vLLM 的 metrics 设计](https://docs.vllm.ai/en/latest/design/metrics/)可用于对照指标边界，采集时要记录测量起止点。

**压测多做完了 4 条，为什么还不敢上线？** 这次用活动助手的毫秒日志，不把模拟器的 tick 当作毫秒。两套配置各回放同样的 100 条请求，观察 10 秒。算达标要同时满足：在窗口内答完、内容正确、首词不超过 150 ms、每段输出间隔都不超过 50 ms。

<!-- widget:event-case -->

旧版完成 94 条，88 条达标；新版完成 98 条，80 条达标。先把没做完的和做完但不合格的分开。旧版是 6 和 6，新版是 2 和 18。**少了 4 条没做完的，却多出 12 条做完也没达标的。**

<!-- path:result -->

新版每秒完成 9.8 条，达标吞吐（goodput）却只有 8.0 条/秒。假设其他结果不变，救回 8 条也只是追平旧版的 8.8。得救回第 9 条才超过它。

时间从哪儿量也要约好。刚才那条答对的「周四 18 点」，从引擎入队算首词是 140 ms，从手机发起到显示是 156 ms。这里按引擎口径计。若目标换成用户看到的时间，两组都要按客户端日志重新统计，不能只改这一条。

## 改参数时，先写下你的预测 {#experiments}

<!-- path:optional -->

复制默认 `input.json`，修改后使用 `--input` 与新输出目录运行：

```bash
python3 run_lab.py serving \
  --input /tmp/serving-01/input-edited.json --output /tmp/serving-02
```

| 改动 | 观察什么 | 为什么值得做 |
| --- | --- | --- |
| `kv_capacity` 从 32 降为 16 | 准入时间与预留峰值 | 不是增加 max_active 就能容纳更多请求 |
| `prefill_chunk` 从 2 改为 1 或 4 | 长、短请求各自的 TTFT | chunk 大小改变等待分配 |
| 给 long 加 `deadline: 3` | 到期后不再计算、容量释放 | 超时不是成功返回一个空答案 |
| 去掉取消事件 | 其他请求的排队与完成时间 | 被取消请求也会影响同批用户 |
| 把某请求总长度设得大于容量 | 直接 rejected，后面的仍能继续 | 避免永远无法满足的队首阻塞 |

这里要求 `max_active <= token_budget`，确保每轮能给所有 decode 请求一个单位；输入不符合这个教学假设会报错。真实调度器不必使用相同约束。

## 从模拟器走到 vLLM / SGLang {#real-stack}

<!-- path:step -->

这一步不是把 tick 数乘个系数。要把相同的**观测与对照方法**搬过去，重新测：

| 要固定的条件 | 要记录的产物 |
| --- | --- |
| 模型 revision、tokenizer、dtype、框架版本 | 完整启动配置与环境 |
| 输入长度、输出上限、到达速率 | 请求 trace；不要只用等长 prompt |
| warmup 与测量区间 | 哪些请求不计入正式统计 |
| prefix 重用比例和 cache 状态 | 冷缓存、热缓存分别报告 |
| 超时、取消与失败规则 | 所有请求的状态，而非只存成功答案 |
| 并发 / 到达率逐档增加 | TTFT、token 间隔、吞吐、显存和错误率曲线 |

vLLM 的 chunked prefill 会将长输入切分，并优先安排 decode；可用 token 预算再用于 prefill。具体默认值和限制随版本变化，按[官方调优文档](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill)与实际启动参数核对。本例借用了这个取舍，不模拟其真实执行与缓存实现。

继续看 [vLLM / SGLang 整体拆解](../06-systems/inference-frameworks.md)：API、调度器、KV 管理、model runner、kernel 分别负责什么。要比较框架，先约束相同工作负载；如果改了 quantization、输出长度或缓存命中，不能全归功于调度器。

## 最后交付的，不只是一个吞吐数字 {#handoff}

至少保留请求输入、每条请求的结果、逐轮 trace、配置和容量检查。能解释一个短请求为什么等了 8 ticks，以及取消后哪些资源被释放，比展示一个孤立的“吞吐提升”更有用。

```bash
python3 -m unittest test_serving_queue
```

这个阶段没有真实 HTTP 服务、GPU benchmark、自动扩容或跨机 KV 传输。后续可以先按[推理服务设计题](queues-and-failures.md)补入口与过载策略，再选择一个真实引擎做小规模压测。
