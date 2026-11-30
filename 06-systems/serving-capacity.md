# 首 token 有上限时，一张卡能接多少请求？

**中文** · [English](serving-capacity.en.md)

> 最近审阅：2026-11 · 前置：[Prefill 与 decode](runtime-reading/prefill-decode.md)、[decode 的 roofline 算例](../12-infra/performance.md#decode-batching)

上线前常会被问到：首 token 延迟的 P99 要在 1 秒以内，一张卡每秒能接多少请求？只报满载时每秒多少 token 还不够。用户等第一个 token 的时间由三段组成：排队等空位、自己的 prefill，以及和别的请求挤在同一轮计算里多等的那一点。

这一篇把前几站的道理放进同一个算例。先用 roofline 估 decode 一步和 prefill 各要多久，再算满载时每秒最多完成几条，最后加上排队，看首 token 延迟的 P99 在哪里撞线。数字都按公开规格算，是上限，不是实测；实测计划写在最后。

## 先把题目定下来 {#setup}

| 项目 | 取值 | 来源 |
| --- | --- | --- |
| GPU | RTX 4090，24 GB GDDR6X，显存带宽 1008 GB/s | [Ada 架构白皮书 V2.02](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)表 2 |
| 峰值算力 | FP16 Tensor Core、FP32 累加、dense：165.2 TFLOPS | 同上 |
| 模型 | Qwen3-4B：4.0B 参数，不含 embedding 为 3.6B；36 层，8 个 KV 头，头维度 128 | [模型卡](https://huggingface.co/Qwen/Qwen3-4B)、[config](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) |
| 权重 | 4-bit 的 GGUF 文件 `Qwen3-4B-Q4_K_M.gguf`，2,497,280,256 字节，约 2.5 GB | [Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) |
| KV cache | FP16，每个 token $2\times36\times8\times128\times2=147456$ 字节，即 144 KiB | 由上面两行算出 |
| 请求 | 输入 512 个 token，输出固定 128 个 | 教学假设 |
| 两种设置 | 最多 2 条或 8 条请求一起 decode，也就是槽位数，例如 llama.cpp server 的 `--parallel` | 教学假设 |

选一张消费级显卡，是因为后面要在它上面实测；换成 H100 和 7B 模型，算法一样，见 [roofline](../12-infra/performance.md#roofline)。这张卡的屋脊点是 $165.2\times10^{12}/(1008\times10^{9})\approx164$ FLOP/byte：每从显存读 1 字节，要做 164 次以上运算，算力才会成为上限。

## Decode 一步：几条请求共用一次权重读取 {#decode-step}

一步 decode 里，每条正在输出的请求各前进 1 个 token。权重不管有几条请求，都只读一遍；每条请求还要读自己的 KV。设一起 decode 的请求有 $B$ 条，平均上下文 $L$ 取 576（输入 512，加上已输出的一半），一步的时间下限是：

$$
T_{\rm step}(B)\approx\max\!\left(\frac{2NB}{P},\ \frac{W+B\,L\,b_{\rm kv}}{\mathrm{BW}}\right).
$$

$N$ 是参数量，$P$ 是峰值算力，$W$ 是权重的字节数，$b_{\rm kv}$ 是每个 token 的 KV 字节数，$\mathrm{BW}$ 是显存带宽。576 个位置的 attention 运算约 0.34 GFLOP，比每个 token 约 8 GFLOP 的矩阵乘小得多，这里先不计。

| $B$ | 每步下限 | 每条请求 tokens/s | 合计 tokens/s |
| ---: | ---: | ---: | ---: |
| 1 | 2.56 ms | 390 | 390 |
| 2 | 2.65 ms | 378 | 756 |
| 8 | 3.15 ms | 317 | 2,538 |
| 16 | 3.83 ms | 261 | 4,182 |
| 32 | 5.17 ms | 193 | 6,185 |

$B=1$ 时，一步要读约 2.58 GB，只做约 8 GFLOP，算术强度约 3 FLOP/byte，离 164 很远。从 1 条加到 8 条，每条请求只慢了约两成，合计吞吐却涨了 6.5 倍，因为多读的只是每条约 85 MB 的 KV。到 $B=32$，运算也只要 1.6 ms，仍比读数据的 5.2 ms 短，还是带宽说了算。

Decode 慢在读，不在算：多加几条请求，权重还是只读一遍，所以合计吞吐涨得快，每条请求只慢一点。
{: .keypoint }

量化省下的正是这 2.5 GB 权重和 KV 的字节，见[量化](../12-infra/quantization/README.md)。

## Prefill：一次算完 512 个位置 {#prefill}

Prefill 把 512 个输入位置一起送进矩阵乘法。每个位置约 $2\times3.6\times10^{9}$ FLOP（embedding 只是查表；词表投影只为最后一个位置算），合计约 $3.7\times10^{12}$ FLOP，按峰值至少 22.3 ms；读一遍权重只要 2.5 ms。算术强度约 1,480 FLOP/byte，在屋脊点右边很远，受算力限制。

所以卡空闲时，首 token 延迟的下限就是这二十多毫秒，再加上分词和网络。麻烦在于 prefill 也占着整张卡：不做分块预填充时，一条新请求算 prefill 的 22 ms 里，正在输出的请求都在等，用户会看到输出间隔里的一次停顿。怎样把长输入切开、和 decode 拼进同一轮，见[一次请求怎样跑完](llm-serving.md#token-budget)。

## 满载时，每秒最多完成几条？ {#ceiling}

把一条请求占用的 GPU 时间加起来：自己的 prefill，加上 128 步 decode 里分摊到它头上的那一份。所有槽位一直满着时：

$$
t_{\rm req}(B)\approx t_{\rm prefill}+\frac{128\,T_{\rm step}(B)}{B},\qquad
\lambda_{\max}=\frac{1}{t_{\rm req}(B)}.
$$

| $B$ | decode 分摊 | prefill | 每条合计 | 每秒最多完成 | prefill 占比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 169.3 ms | 22.3 ms | 191.7 ms | 5.2 条 | 12% |
| 8 | 50.4 ms | 22.3 ms | 72.7 ms | 13.7 条 | 31% |
| 16 | 30.6 ms | 22.3 ms | 52.9 ms | 18.9 条 | 42% |
| 32 | 20.7 ms | 22.3 ms | 43.0 ms | 23.3 条 | 52% |

$B$ 越大，decode 摊到每条请求上越便宜，prefill 的占比就从一成多涨到一半。再往上加 $B$，换来的容量越来越少，瓶颈换成了 prefill。分块预填充、把 prefill 和 decode 放到不同 GPU 上，处理的就是这一段，见[多卡部署](inference-frameworks.md#deployment-map)。

显存在这里还不是限制：$B=32$ 时每条按 640 个 token 算，KV 合计约 3.0 GB，加上 2.5 GB 权重，离 24 GB 还远。输入换成几千 token，先撞上的可能就是 KV 容量，算法见 [KV 显存预算](../00-foundations/deep-dives/kv-cache-and-inference.md#inference-budget)。

## 加上排队：首 token 延迟在哪里撞线？ {#queueing}

上面的上限没给排队留任何余量。请求在随机时刻到达，越接近上限，队伍越容易排长，见[排队与故障](../15-ai-infrastructure-and-distributed-systems/queues-and-failures.md#queue)。下面的小程序模拟这件事：请求按泊松过程到达；引擎每一轮先把等待的请求放进空出来的槽位，算它们的 prefill，同时让正在输出的请求各前进 1 个 token；每一轮的耗时仍按上面的下限算。

```python
import random

BW = 1008e9                     # RTX 4090 memory bandwidth, bytes/s
PEAK = 165.2e12                 # FP16 Tensor, FP32 accumulate, dense, FLOP/s
WEIGHTS = 2_497_280_256         # Qwen3-4B-Q4_K_M.gguf, bytes
PARAMS, NON_EMB = 4.0e9, 3.6e9  # all parameters / without the embedding table
KV_TOKEN = 2 * 36 * 8 * 128 * 2  # K and V, layers, KV heads, head dim, FP16 bytes
N_IN, N_OUT = 512, 128


def step_s(batch, prefill=0, context=N_IN + N_OUT // 2):
    """Lower bound for one engine step: `batch` requests decode one token
    each, and `prefill` prompt positions are computed in the same step."""
    flops = 2 * PARAMS * batch + 2 * NON_EMB * prefill
    moved = WEIGHTS + batch * context * KV_TOKEN
    return max(flops / PEAK, moved / BW)


def ceiling(slots):
    """Requests per second when every slot is always busy."""
    return 1 / (step_s(0, N_IN) + N_OUT * step_s(slots) / slots)


def ttft_p99(rate, slots, n=3000, seed=0):
    """Poisson arrivals; each step admits waiting requests into free slots,
    runs their prefill with one decode token for every running request."""
    rng, t, arrivals = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        arrivals.append(t)
    now, i, waiting, running, ttft = 0.0, 0, [], [], []
    while i < n or waiting or running:
        while i < n and arrivals[i] <= now:
            waiting.append(arrivals[i])
            i += 1
        if not waiting and not running:
            now = arrivals[i]
            continue
        new = [waiting.pop(0) for _ in range(min(len(waiting), slots - len(running)))]
        now += step_s(len(running), N_IN * len(new))
        running = [k + 1 for k in running if k + 1 < N_OUT] + [1] * len(new)
        ttft += [now - a for a in new]
    ttft = sorted(ttft[n // 10:])
    return ttft[int(0.99 * (len(ttft) - 1))]


for b in (1, 2, 8, 16, 32):
    s = step_s(b)
    print(f"B={b:2}: step {s * 1e3:.2f} ms, {1 / s:.0f} tok/s each, {b / s:.0f} tok/s total")
print(f"prefill of {N_IN} positions: {step_s(0, N_IN) * 1e3:.1f} ms")
for slots, rates in ((2, (2, 3, 3.5, 4, 4.5)), (8, (6, 10, 12, 12.5, 13))):
    p99 = ", ".join(f"{r}: {ttft_p99(r, slots):.2f} s" for r in rates)
    print(f"{slots} slots: ceiling {ceiling(slots):.1f} req/s; TTFT p99 by rate -> {p99}")
```

种子取 0、丢掉前 10% 的请求时，2 个槽位在每秒 3.5 条时 P99 是 0.96 秒，4 条时已经 1.25 秒；8 个槽位在每秒 12.5 条时 0.90 秒，13 条时 1.25 秒。换 5 个种子，用二分法找 P99 刚好到 1 秒的到达率：

| 槽位 | 满载上限 | P99 < 1 秒时最多（5 个种子） | 约占上限 |
| ---: | ---: | ---: | ---: |
| 2 | 5.2 条/秒 | 3.1–3.7 条/秒 | 60%–71% |
| 8 | 13.7 条/秒 | 11.3–12.8 条/秒 | 82%–93% |

为什么 8 个槽位能用到上限的九成，2 个槽位只能用到六七成？2 个槽位时，一条请求要占住槽位约 0.36 秒；两个都忙时，新来的请求只能等其中一个结束。到达是随机的，这种情况远在 GPU 忙满之前就经常出现。8 个槽位时，新请求几乎总能找到空位，最多等一轮；只有很接近上限时，才排起队来。这和超市一样：同样忙的收银员，8 个口共用一条队，比只开 2 个口等得少。

代价是每个用户的输出变慢：每条请求从每秒 378 个 token 降到 317 个，约慢 16%；一起算的请求多了，插进来的 prefill 也更频繁，输出间隔里的停顿更多。在这个模型里，守住 1 秒的 P99 目标时，8 个槽位能接的请求约是 2 个槽位的 3.5 倍，所以选 8。如果产品更在乎每个用户的输出速度，例如长篇生成，就要把这 16% 一起算进去。

容量要按首 token 延迟曲线开始陡升的位置定，不能按满载吞吐定；槽位越少，这个位置离满载越远。
{: .keypoint }

## 这些估算会在哪里偏？ {#limits}

- **峰值打不满。** 真实 kernel 只能用到带宽和算力的一部分，4-bit 权重还要反量化，prefill 离 Tensor Core 峰值往往更远。真实容量会比上表低；两种设置之间的比例还能不能保持，要靠实测。
- **长度是固定的。** 真实请求长短不一，长输入的 prefill 带来更长的停顿和更重的尾延迟。
- **没算的开销。** 分词、chat 模板、HTTP、采样和 CPU 调度都没计入；引擎每一轮能放进的 token 数也有上限，长输入可能拆成几轮。
- **到达是泊松的。** 真实流量有突发，同样的平均到达率下 P99 会更差。
- **P99 本身有噪声。** 每个点只有约 2,700 个样本；换一个种子，撞线的到达率就差了一成多。拿实测的 P99 做决定时，也要重复几次。

## 下一步：在这张 4090 上实测 {#measure}

计划如下，还没有运行。用 llama.cpp server 和同一个 4-bit 模型，`--parallel 2` 与 `--parallel 8` 各跑一遍；请求用固定种子生成，每条前缀都不同，不会命中缓存，输入长度与本篇的假设对齐，输出固定 128 个 token。到达按泊松过程，从低到高逐档加大。每条请求记录首 token 延迟、服务端报告的 prefill 时间、两者之差（也就是排队），以及它的 decode 速度；同时每 0.5 秒读一次服务端统计，看正在算和在等的请求各有几条。

要检查的预测有三条：

1. 从 2 个槽位换到 8 个，每条请求的 decode 速度只降一两成；
2. 在 P99 < 1 秒的目标下，8 个槽位能接住多得多的请求；
3. 2 个槽位先因排队撞线，等待数先涨起来；8 个槽位要更接近上限才撞线。

实测结果会附上软件版本、驱动和请求条件。和本篇估算对不上的地方，会写明差在哪一段。
