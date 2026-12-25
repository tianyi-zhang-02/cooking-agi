# How many requests can one GPU take when the first token has a deadline?

[中文](serving-capacity.md) · **English**

> Last reviewed: 2026-11 · Prerequisites: [Prefill & decode](runtime-reading/prefill-decode.en.md), [the decode roofline example](../12-infra/performance.en.md#decode-batching)

Before a launch someone asks: if time to first token (TTFT) must stay under 1 second at P99, how many requests per second can one GPU take? Peak tokens per second does not answer that. The wait for the first token has three parts: queueing for a free slot, the request's own prefill, and the extra time spent sharing each step with other requests.

First use the roofline to estimate the time for prefill and one decode step. Add them up for a full-load throughput baseline. Then let requests arrive at random and see when P99 time to first token (TTFT) crosses one second. The estimates use published specs and the queue is simulated. The measurement plan comes at the end.

## The setup {#setup}

<!-- path:step -->

| Item | Value | Source |
| --- | --- | --- |
| GPU | RTX 4090, 24 GB GDDR6X, 1008 GB/s memory bandwidth | [Ada architecture whitepaper V2.02](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), Table 2 |
| Peak compute | FP16 Tensor Core, FP32 accumulate, dense: 165.2 TFLOPS | Same |
| Model | Qwen3-4B: 4.0B parameters, 3.6B without the embedding; 36 layers, 8 KV heads, head dimension 128 | [Model card](https://huggingface.co/Qwen/Qwen3-4B), [config](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) |
| Weights | 4-bit GGUF file `Qwen3-4B-Q4_K_M.gguf`, 2,497,280,256 bytes, about 2.5 GB | [Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) |
| KV cache | FP16, $2\times36\times8\times128\times2=147456$ bytes per token, or 144 KiB | Computed from the two rows above |
| Requests | 512 input tokens, exactly 128 output tokens | Teaching assumption |
| Two settings | At most 2 or 8 requests decode together: the number of slots, such as `--parallel` in llama.cpp server | Teaching assumption |

A consumer card is used because the plan is to measure on one later. With an H100 and a 7B model the method is the same; see [the roofline](../12-infra/performance.en.md#roofline). This card's ridge point is $165.2\times10^{12}/(1008\times10^{9})\approx164$ FLOP/byte: an operation has to do more than 164 operations per byte read from memory before compute becomes the limit.

## One decode step: requests share one read of the weights {#decode-step}

<!-- path:step -->

In one decode step every request that is producing output moves forward by one token. The weights are read once however many requests there are; each request also reads its own KV. With $B$ requests decoding together and an average context $L$ of 576 (512 input tokens plus half the output), a lower bound for one step is:

$$
T_{\rm step}(B)\approx\max\!\left(\frac{2NB}{P},\ \frac{W+B\,L\,b_{\rm kv}}{\mathrm{BW}}\right).
$$

$N$ is the parameter count, $P$ the peak compute, $W$ the bytes of weights, $b_{\rm kv}$ the KV bytes per token, and $\mathrm{BW}$ the memory bandwidth. The attention arithmetic over 576 positions is about 0.34 GFLOP, small next to the roughly 8 GFLOP of matrix multiplies per token, so it is left out here.

| $B$ | Step lower bound | Tokens/s per request | Tokens/s total |
| ---: | ---: | ---: | ---: |
| 1 | 2.56 ms | 390 | 390 |
| 2 | 2.65 ms | 378 | 756 |
| 8 | 3.15 ms | 317 | 2,538 |
| 16 | 3.83 ms | 261 | 4,182 |
| 32 | 5.17 ms | 193 | 6,185 |

<!-- path:result -->

At $B=1$ a step reads about 2.58 GB and does about 8 GFLOP: about 3 FLOP per byte, far below 164. Going from 1 to 8 requests makes each request only about a fifth slower, while total throughput grows 6.5 times, because the only extra reading is about 85 MB of KV per request. Even at $B=32$ the arithmetic takes 1.6 ms against 5.2 ms of reading, so bandwidth still sets the pace.

Decode is slow because of reading, not arithmetic: extra requests reuse the same read of the weights, so total throughput rises fast while each request slows only a little.
{: .keypoint }

Those 2.5 GB of weights and the KV bytes are exactly what quantization shrinks; see [quantization](../12-infra/quantization/README.en.md).

## Prefill: 512 positions in one go {#prefill}

<!-- path:step -->

Prefill sends all 512 input positions through the matrix multiplies together. Each position costs about $2\times3.6\times10^{9}$ FLOP (the embedding is a lookup, and the vocabulary projection runs only for the last position), about $3.7\times10^{12}$ FLOP in all, so at least 22.3 ms at peak, while reading the weights once takes only 2.5 ms. At about 1,480 FLOP per byte it sits far to the right of the ridge point and is limited by compute.

So on an idle GPU, TTFT cannot go below these twenty-odd milliseconds plus tokenization and the network. The catch is that prefill also occupies the whole GPU. If prefill and decode run separately, the requests already producing output wait during a newcomer's 22 ms, and their users see a pause between tokens. For how long inputs are split and mixed with decode in one step, see [how one request runs](llm-serving.en.md#token-budget).

## A full-load throughput baseline {#ceiling}

<!-- path:step -->

Start with separate prefill and decode passes. To return 128 tokens, sample the first one from the final prefill logits. That leaves **127 decode steps**. If all $B$ slots are busy at every decode step, a request pays for its own prefill plus one share of those 127 steps:

$$
t_{\rm req}(B)\approx t_{\rm prefill}+\frac{127\,T_{\rm step}(B)}{B},\qquad
\lambda_{\rm serial}=\frac{1}{t_{\rm req}(B)}.
$$

| $B$ | Decode share | Prefill | Per request | Requests/s | Prefill fraction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 168.0 ms | 22.3 ms | 190.3 ms | 5.3 | 12% |
| 8 | 50.0 ms | 22.3 ms | 72.3 ms | 13.8 | 31% |
| 16 | 30.4 ms | 22.3 ms | 52.7 ms | 19.0 | 42% |
| 32 | 20.5 ms | 22.3 ms | 42.8 ms | 23.3 | 52% |

The larger $B$ is, the cheaper decode becomes per request, and prefill grows from about an eighth of the cost to half. Raising $B$ further buys less and less capacity because prefill has become the bottleneck. Chunked prefill and running prefill and decode on different GPUs both deal with this part; see [multi-GPU deployment](inference-frameworks.en.md#deployment-map).

Memory is not the limit here. At $B=32$, with 640 tokens per request, the KV adds up to about 3.0 GB; with 2.5 GB of weights that is far from 24 GB. With inputs of several thousand tokens, KV capacity may be what runs out first; see the [KV memory budget](../00-foundations/deep-dives/kv-cache-and-inference.en.md#inference-budget).

## Add queueing: where does TTFT cross the line? {#queueing}

<!-- path:step -->

Now change the scheduler. Requests arrive according to a Poisson process. At the start of each round, fill free slots from the queue. **Run each new prompt in full alongside one decode step for each ongoing request.** Combine the work, then take the larger of compute time and memory time, not the sum of two separate passes. The table above is a reference, not a hard limit on this mixed scheduler. See [queues and failures](../15-ai-infrastructure-and-distributed-systems/queues-and-failures.en.md#queue).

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

Fix the seed at 0 and discard the first 10% of requests. With two slots, raising the arrival rate from 3.5 to 4 requests per second pushes P99 from 0.96 to 1.25 seconds. With eight slots, going from 12.5 to 13 requests per second pushes it from 0.90 to 1.25 seconds. To estimate where P99 reaches one second, run ten bisection steps between zero and the serial baseline for each seed from 0 through 4:

| Slots | Serial baseline | Near a 1 s P99 (5 seeds) | Share of baseline |
| ---: | ---: | ---: | ---: |
| 2 | 5.3 req/s | 3.1–3.7 req/s | 60%–70% |
| 8 | 13.8 req/s | 11.3–12.8 req/s | 82%–92% |

Why do eight slots get closer to the baseline than two? Think of a single checkout line. With two slots, a request occupies one for about 0.36 seconds. When both are busy, a new arrival has to wait for a departure. More checkouts sharing the line give it more chances to get in.

That does not guarantee a wait of at most one round. Run the last two lines at 12.5 requests/s with eight slots and seed 0. After warm-up, **1,583 of 2,700** requests missed at least two admission rounds. Count from the first round in which a request could have been admitted. Rounds vary in duration, so a round count is not a latency in milliseconds.

More slots slow the stream down. At full load, decode speed per request falls from 378 to 317 tokens per second, a 16% drop. Prefills can add pauses too. For a one-second P99 time to first token, the five runs average about 12.3 requests per second with eight slots versus 3.5 with two. That gives eight slots about 3.5 times the capacity, so eight makes sense here. For long answers, users may care more about how quickly the next few hundred tokens arrive. Then the 16% matters.

Size capacity by where the TTFT curve starts to climb steeply, not by full-load throughput; the fewer the slots, the further that point sits below full load.
{: .keypoint }

## Where can these estimates go wrong? {#limits}

<!-- path:optional -->

- **Peaks are not reached.** Real kernels use only part of the bandwidth and compute, 4-bit weights also need dequantizing, and prefill usually falls even further short of Tensor Core peak. Real capacity will be lower than the tables; whether the ratio between the two settings holds needs a measurement.
- **Lengths are fixed.** Real requests vary in length, and long inputs bring longer pauses and a heavier tail.
- **Overheads are left out.** Tokenization, the chat template, HTTP, sampling and CPU scheduling are not counted, and engines cap the tokens per step, so a long input may be split across several steps.
- **Arrivals are Poisson.** Real traffic comes in bursts, which makes P99 worse at the same average rate.
- **P99 itself is noisy.** Each point rests on about 2,700 samples, and a different seed moves the crossing rate by more than a tenth. A decision based on a measured P99 needs repeated runs too.

## Next: measure it on the same RTX 4090 {#measure}

<!-- path:optional -->

This is the plan; it has not been run. llama.cpp server runs the same 4-bit model once with `--parallel 2` and once with `--parallel 8`. Requests come from a fixed seed, each with a different prefix so nothing hits the cache, with input lengths matched to this page and exactly 128 output tokens. Arrivals follow a Poisson process at increasing rates. Each request records its TTFT, the prefill time the server reports, their difference (which can include tokenization and transport), queue time from arrival and admission timestamps, and its decode speed; every 0.5 seconds the server's counters show how many requests are running and how many are waiting.

Three predictions to check:

1. Moving from 2 slots to 8 makes each request's decode only 10–20% slower;
2. Under the P99 < 1 s target, 8 slots take far more requests;
3. 2 slots cross the line first because of queueing, with the waiting count rising early; 8 slots cross only close to their serial baseline.

The results will come with software versions, the driver and the request conditions. Where they disagree with the estimates here, the write-up will say which part of the time was off.
