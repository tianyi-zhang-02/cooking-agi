# 首 token 有上限时，一张卡能接多少请求？

**中文** · [English](serving-capacity.en.md)

> 最近审阅：2026-11 · 前置：[Prefill 与 decode](runtime-reading/prefill-decode.md)、[decode 的 roofline 算例](../12-infra/performance.md#decode-batching)

上线前常会被问到：首 token 延迟的 P99 要在 1 秒以内，一张卡每秒能接多少请求？只报满载时每秒多少 token 还不够。用户等第一个 token 的时间由三段组成：排队等空位、自己的 prefill，以及和别的请求挤在同一轮计算里多等的那一点。

先用 roofline 估算 prefill 和一步 decode 各要多久，再把它们加起来，算一个满载时的吞吐基准。最后让请求随机到达，看首 token 延迟（TTFT）的 P99 什么时候超过 1 秒。前两步用公开规格估算，最后一步跑的是排队模拟，都不是显卡实测。实测计划在文末。

## 先把题目定下来 {#setup}

<!-- path:step -->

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

<!-- path:step -->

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

<!-- path:result -->

$B=1$ 时，一步要读约 2.58 GB，只做约 8 GFLOP，算术强度约 3 FLOP/byte，离 164 很远。从 1 条加到 8 条，每条请求只慢了约两成，合计吞吐却涨了 6.5 倍，因为多读的只是每条约 85 MB 的 KV。到 $B=32$，运算也只要 1.6 ms，仍比读数据的 5.2 ms 短，还是带宽说了算。

Decode 慢在读，不在算：多加几条请求，权重还是只读一遍，所以合计吞吐涨得快，每条请求只慢一点。
{: .keypoint }

量化省下的正是这 2.5 GB 权重和 KV 的字节，见[量化](../12-infra/quantization/README.md)。

## Prefill：一次算完 512 个位置 {#prefill}

<!-- path:step -->

Prefill 把 512 个输入位置一起送进矩阵乘法。每个位置约 $2\times3.6\times10^{9}$ FLOP（embedding 只是查表；词表投影只为最后一个位置算），合计约 $3.7\times10^{12}$ FLOP，按峰值至少 22.3 ms；读一遍权重只要 2.5 ms。算术强度约 1,480 FLOP/byte，在屋脊点右边很远，受算力限制。

所以卡空闲时，首 token 延迟的下限就是这二十多毫秒，再加上分词和网络。麻烦在于 prefill 也占着整张卡：如果把 prefill 和 decode 分开执行，一条新请求算 prefill 的 22 ms 里，正在输出的请求都在等，用户会看到输出间隔里的一次停顿。怎样把长输入切开、和 decode 拼进同一轮，见[一次请求怎样跑完](llm-serving.md#token-budget)。

## 满载时，先算一个吞吐基准 {#ceiling}

<!-- path:step -->

先让 prefill 和 decode 分开跑。输出 128 个 token 要做几步？prefill 最后一个位置的 logits 已经能采样第 1 个 token，后面只剩 **127 步 decode**。假设每一步都能凑满 $B$ 条请求，给每条请求算上自己的 prefill，再分摊这 127 步的时间：

$$
t_{\rm req}(B)\approx t_{\rm prefill}+\frac{127\,T_{\rm step}(B)}{B},\qquad
\lambda_{\rm serial}=\frac{1}{t_{\rm req}(B)}.
$$

| $B$ | decode 分摊 | prefill | 每条合计 | 每秒完成 | prefill 占比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 168.0 ms | 22.3 ms | 190.3 ms | 5.3 条 | 12% |
| 8 | 50.0 ms | 22.3 ms | 72.3 ms | 13.8 条 | 31% |
| 16 | 30.4 ms | 22.3 ms | 52.7 ms | 19.0 条 | 42% |
| 32 | 20.5 ms | 22.3 ms | 42.8 ms | 23.3 条 | 52% |

$B$ 越大，decode 摊到每条请求上越便宜，prefill 的占比就从一成多涨到一半。再往上加 $B$，换来的容量越来越少，瓶颈换成了 prefill。分块预填充、把 prefill 和 decode 放到不同 GPU 上，处理的就是这一段，见[多卡部署](inference-frameworks.md#deployment-map)。

显存在这里还不是限制：$B=32$ 时每条按 640 个 token 算，KV 合计约 3.0 GB，加上 2.5 GB 权重，离 24 GB 还远。输入换成几千 token，先撞上的可能就是 KV 容量，算法见 [KV 显存预算](../00-foundations/deep-dives/kv-cache-and-inference.md#inference-budget)。

## 加上排队：首 token 延迟在哪里撞线？ {#queueing}

<!-- path:step -->

换个调度方式。请求按泊松过程到达，每轮开始时，先把排队的请求填进空槽。**这一轮同时算新请求的整段 prefill 和老请求的一步 decode**。两部分一起算 FLOPs 和访存量，再取两种耗时的较大值，不是把两段时间相加。因此上表只是对照，不是这个混合调度器的硬上限。更多排队例子见[排队与故障](../15-ai-infrastructure-and-distributed-systems/queues-and-failures.md#queue)。

```python
import random
from collections import deque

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


def serial_rate(slots):
    decode_share = (N_OUT - 1) * step_s(slots) / slots
    return 1 / (step_s(0, N_IN) + decode_share)


def ttft_samples(rate, slots, n=3000, seed=0):
    """Return (time to first token, missed admission rounds) after warm-up."""
    rng, time, arrivals = random.Random(seed), 0.0, []
    for _ in range(n):
        time += rng.expovariate(rate)
        arrivals.append(time)
    now, index, turn = 0.0, 0, 0
    waiting, running, samples = deque(), [], []
    while index < n or waiting or running:
        while index < n and arrivals[index] <= now:
            waiting.append((arrivals[index], turn))
            index += 1
        if not waiting and not running:
            now = arrivals[index]
            continue
        count = min(len(waiting), slots - len(running))
        new = [waiting.popleft() for _ in range(count)]
        now += step_s(len(running), N_IN * count)
        samples.extend((now - arrival, turn - first_turn) for arrival, first_turn in new)
        running = [done + 1 for done in running if done + 1 < N_OUT]
        if N_OUT > 1:
            running.extend([1] * count)
        turn += 1
    return samples[n // 10:]


def ttft_p99(rate, slots, n=3000, seed=0):
    times = sorted(delay for delay, missed in ttft_samples(rate, slots, n, seed))
    return times[int(0.99 * (len(times) - 1))]


def crossing(slots, seed):
    low, high = 0.0, serial_rate(slots)
    for _ in range(10):
        mid = (low + high) / 2
        if ttft_p99(mid, slots, seed=seed) < 1:
            low = mid
        else:
            high = mid
    return low


for b in (1, 2, 8, 16, 32):
    s = step_s(b)
    print(f"B={b:2}: step {s * 1e3:.2f} ms, {1 / s:.0f} tok/s each, {b / s:.0f} tok/s total")
print(f"prefill of {N_IN} positions: {step_s(0, N_IN) * 1e3:.1f} ms")
for slots, rates in ((2, (2, 3, 3.5, 4, 4.5)), (8, (6, 10, 12, 12.5, 13))):
    p99 = ", ".join(f"{r}: {ttft_p99(r, slots):.2f} s" for r in rates)
    rates_at_target = [crossing(slots, seed) for seed in range(5)]
    print(f"{slots} slots: serial baseline {serial_rate(slots):.1f} req/s; TTFT p99 by rate -> {p99}")
    print(f"near 1 s: {min(rates_at_target):.1f} to {max(rates_at_target):.1f} req/s")
samples = ttft_samples(12.5, 8)
print(sum(missed >= 2 for delay, missed in samples), len(samples))
```

固定随机种子为 0，统计时略过前 10% 的请求。只有 2 个槽位时，到达率从每秒 3.5 条升到 4 条，P99 就从 0.96 秒涨到 1.25 秒。换成 8 个槽位，到达率从每秒 12.5 条升到 13 条，P99 也从 0.90 秒涨到 1.25 秒。要估算 P99 接近 1 秒时的到达率，可以把 0 和表中的基准值作为上下界，用种子 0 到 4 各做 10 次二分查找：

| 槽位 | 串行基准 | P99 接近 1 秒（5 个种子） | 约占基准 |
| ---: | ---: | ---: | ---: |
| 2 | 5.3 条/秒 | 3.1–3.7 条/秒 | 60%–70% |
| 8 | 13.8 条/秒 | 11.3–12.8 条/秒 | 82%–92% |

为什么 8 个槽位能跑到基准的九成左右，2 个槽位却只有六七成？只开两个收银台时，碰上两位顾客都在结账，新来的就得等。这里一条请求大约占住一个槽位 0.36 秒。多开几个口共用一条队，通常更容易等到有人离开。

但“更容易等到”不等于“最多等一轮”。看最后两行代码：每秒 12.5 条、8 个槽位、种子为 0，去掉热身后，2,700 条里有 **1,583 条**到了准入时刻仍没空位，而且至少错过两轮。轮数从请求到达后第一次有资格进场算起。每轮耗时不同，别把等待轮数直接当成毫秒。

多开槽位也有代价。只看满载的 decode，每条请求的输出速度从每秒 378 个 token 降到 317 个，慢了约 16%。新请求的 prefill 还可能让输出停顿。若目标是把首 token 的 P99 控制在 1 秒内，按这 5 次模拟的平均值，8 个槽位每秒能接约 12.3 条，2 个槽位约 3.5 条，相差约 3.5 倍，所以这里选 8 个。换成长篇生成，用户可能更在意后面几百个 token 出得快不快，这时就得把那 16% 也算进去。

容量要按首 token 延迟曲线开始陡升的位置定，不能按满载吞吐定；槽位越少，这个位置离满载越远。
{: .keypoint }

## 这些估算会在哪里偏？ {#limits}

<!-- path:optional -->

- **峰值打不满。** 真实 kernel 只能用到带宽和算力的一部分，4-bit 权重还要反量化，prefill 离 Tensor Core 峰值往往更远。真实容量会比上表低；两种设置之间的比例还能不能保持，要靠实测。
- **长度是固定的。** 真实请求长短不一，长输入的 prefill 带来更长的停顿和更重的尾延迟。
- **没算的开销。** 分词、chat 模板、HTTP、采样和 CPU 调度都没计入；引擎每一轮能放进的 token 数也有上限，长输入可能拆成几轮。
- **到达是泊松的。** 真实流量有突发，同样的平均到达率下 P99 会更差。
- **P99 本身有噪声。** 每个点只有约 2,700 个样本；换一个种子，撞线的到达率就差了一成多。拿实测的 P99 做决定时，也要重复几次。

## 下一步：在这张 4090 上实测 {#measure}

<!-- path:optional -->

计划如下，还没有运行。用 llama.cpp server 和同一个 4-bit 模型，`--parallel 2` 与 `--parallel 8` 各跑一遍；请求用固定种子生成，每条前缀都不同，不会命中缓存，输入长度与本篇的假设对齐，输出固定 128 个 token。到达按泊松过程，从低到高逐档加大。每条请求记录首 token 延迟、服务端报告的 prefill 时间、两者之差（还包括分词、传输等开销），另用到达和准入时间戳计算排队时间，以及它的 decode 速度；同时每 0.5 秒读一次服务端统计，看正在算和在等的请求各有几条。

要检查的预测有三条：

1. 从 2 个槽位换到 8 个，每条请求的 decode 速度只降一两成；
2. 在 P99 < 1 秒的目标下，8 个槽位能接住多得多的请求；
3. 2 个槽位先因排队撞线，等待数先涨起来；8 个槽位要更接近串行基准才撞线。

实测结果会附上软件版本、驱动和请求条件。和本篇估算对不上的地方，会写明差在哪一段。
