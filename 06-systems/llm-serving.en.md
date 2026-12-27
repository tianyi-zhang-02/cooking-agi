# What happens between an LLM request and the answer on screen?

[中文](llm-serving.md) · **English**

> Last reviewed: 2026-10 · Prerequisite: [KV cache](../00-foundations/deep-dives/kv-cache-and-inference.en.md)

On a Sunday afternoon you buy a latte at the coffee shop on the corner. The receipt says you ordered at 14:02:00. The barista needs only 60 seconds to make one, yet the cup reaches your hand at 14:04:36, a full 156 seconds after you ordered. **Where did the other 96 seconds go?**

![A coffee shop counter: the register, two cups waiting (yours last), the espresso machine and the pickup point. Below, a time bar from ordering at 14:02:00 to the cup in hand at 14:04:36: register 6 s, waiting 80 s, making 60 s, handover 10 s](assets/scene-coffee-wait.en.svg)

The cashier took 6 seconds to key in the order. Two cups were ahead of yours, so it waited 80 seconds before the barista started on it. Once it was made, calling your name and handing it over took another 10 seconds. 6 + 80 + 10 is exactly 96. Only the 60 seconds in the middle went into making coffee.

An LLM request works the same way. A model that feels fast on its own can feel slow on a website. Suppose the engine takes 60 ms to process the prompt and sample the first token, but the client waits 156 ms to receive it. Where did the other 96 ms go?

We'll stick to ordinary autoregressive generation. Speculative decoding, hybrid-state models, and cross-machine caches introduce other execution paths.

## Start with who does what {#request-map}

<!-- path:step -->

<figure class="worked-update">
<ol>
<li><small>01 · API server</small><strong>Receive and prepare</strong><span>Validate the request, apply the chat template, and prepare text, images, or other inputs.</span></li>
<li><small>02 · Engine / scheduler</small><strong>Choose this iteration's work</strong><span>Manage queues, check cache and token budgets, and assign positions to compute.</span></li>
<li><small>03 · Worker → output</small><strong>Compute and return output</strong><span>Run the model and sample tokens; turn those tokens into text, handling stops and cleanup.</span></li>
</ol>
<figcaption>Unfinished requests return to scheduling. Requests make progress together; the service need not finish one answer before starting another.</figcaption>
</figure>

vLLM V1 separates API handling, engine-core scheduling and KV management, and GPU execution. These are responsibilities, not a claim that every deployment runs exactly three processes. Compare the [official architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) with the [V1 process architecture in v0.31.0](https://docs.vllm.ai/en/v0.31.0/design/arch_overview/#v1-process-architecture). The versioned documentation helps identify responsibilities; it does not change the source revision pinned below.

## Trace a short request {#request-trace}

<!-- path:step -->

Call the request R. Its prepared prompt is `[A, B, C]` and the whole answer is `[D, E]`. Each letter stands for one token. Assume the engine reuses no prefix, D and E arrive separately, and the request ends when E arrives.

The timings come from the [model service example](../15-ai-infrastructure-and-distributed-systems/serving-system.en.md#timeline). Start the clock when the client sends R and ignore travel time to the server.

| Time | What happens to R? | What to watch for |
| --- | --- | --- |
| 0–6 ms | The API server validates parameters and length, then applies the chat template. | Roles and separators take up positions too. A character count won't give the token count. |
| 6 ms | The engine records the request ID and sampling settings, then queues R. | HTTP acceptance doesn't mean the GPU has started on R. |
| 86 ms | The scheduler checks for a cached prefix and assigns KV slots and a budget for the remaining work. | A cache hit can still leave some work and a wait. |
| 146 ms | Prefill finishes processing A, B, C. The engine samples D from the output at C. | The cache holds K/V for A, B, C but not D. |
| 156 ms | The client receives D. | The engine can keep going before D arrives. |
| 176 ms | The client receives E, completing the answer. | The 20 ms gap isn't necessarily 20 ms of GPU work. |

<!-- path:result -->

R joined the queue at 6 ms and got a turn at 86 ms. That's `86 − 6 = 80 ms` just waiting. Add 6 ms of input preparation and 10 ms to deliver D after sampling, and we've accounted for all 96 ms.

> The coffee-shop analogy covers only the time sheet: 60 seconds making, 96 seconds waiting. This barista finishes one cup before starting the next. An engine computes many requests together in each round, and an answer that is not finished goes back into the next round. And the first token is only the start of the answer; the rest arrive round by round.

Where did E come from? The next decode step feeds D back through the model, computes its K/V, and samples E from the output at D. The cache didn't hold a ready-made answer. If generation stops at E, the model never needs to compute E's own K/V.

Both D and E require sampling. Each time the model selects a token, it applies the sampling rules to the scores (logits) at the relevant position. If the first chunk of prefill ends at B, we don't yet have the scores at C. That's why an intermediate chunk usually can't start the answer.

Now suppose D and E together encode a single character. D alone wouldn't be enough to display it at 156 ms. The output processor assembles text, checks for stop strings that may span several updates, buffers output as needed, and cleans up when the request ends. One network message need not correspond to one token. See [`AsyncLLM.generate`](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/async_llm.py) and the [output processor](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/output_processor.py) at the pinned revision.

## A long prompt arrives while others are streaming {#token-budget}

<!-- path:step -->

Suppose a 10-token prompt arrives just as the engine samples D. Does R have to wait for all ten positions before it can get E?

This time, let R continue past E so that R and one other active stream each have at least three decode steps left. Give each iteration a budget of six input positions. Schedule decode first: one position per stream, with R using its first turn to process D. That leaves `6 − 2 = 4` positions for the new prompt.

| Iteration | Existing requests | New prompt processed | Prompt still waiting |
| --- | ---: | ---: | ---: |
| 1 | 2 tokens | 4 tokens | 6 |
| 2 | 2 tokens | 4 tokens | 2 |
| 3 | 2 tokens | 2 tokens | 0 |

At the end of the first iteration, the engine can sample E for R even though six positions of the new prompt remain. Both streams advance every round. The newcomer can't get its first token until prefill finishes in round 3. Raise the budget to 12 and all `2 + 10` positions fit in one round. That saves the newcomer two rounds, but a longer first round could delay E.

Each row represents one forward pass in this example. The CPU can [plan the next pass early](#source-route) without changing which positions the GPU processes in this one. You can't convert rounds directly into milliseconds. A prefill position and a decode position can cost different amounts. KV capacity, batch shapes, priorities, and kernels also matter. [Performance: decode batching](../12-infra/performance.en.md#decode-batching) explains how a larger batch can shift the bottleneck from bandwidth to compute.

<!-- widget:step-chunked-prefill -->

<details markdown="1">
<summary>Check the chunk sizes with a small function</summary>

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

This checks a budget with fixed decode demand. It does not simulate vLLM, request completion, preemption, or recomputation after preemption.

</details>

The [vLLM tuning guide](https://docs.vllm.ai/en/latest/configuration/optimization/) discusses the tradeoff between time to first token (TTFT) and inter-token latency (ITL). The [V1 scheduler at our pinned revision](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/core/sched/scheduler.py) does not maintain two entirely separate prefill and decode phases: it tracks computed positions and assigns additional work. Our table explains the budget without pretending to reproduce that implementation.

**How can one extra reader cost a whole round?** Go back to the short notice. B arrives with six unread tokens, a budget of four positions per round and no prefix reuse. A has seen “Thu” and needs two more decode passes. What if another reader, C, also needs two passes?

<!-- widget:event-case -->

Give each active stream one slot per round. With just A, B gets 3 + 3. Add C and B gets 2 + 2 + 2, so its first token arrives in round three. A and C are done by then. B needs only two of the four available slots; another request could use the rest.

If both streams lasted throughout, $\lceil 6/(4-2)\rceil=3$ would also give the right answer. But they finish in round two. Try an eight-token B instead. The split is **2 + 2 + 4**, still three rounds. The fixed-budget formula predicts four. In continuous batching the scheduler checks who’s still active every round.

## Cancellation has to reach the engine {#request-lifecycle}

<!-- path:optional -->

Suppose R allows up to 50 tokens and the user closes the page after five. Should R still get a position in the next round? Left running, it could consume GPU time and KV capacity for up to 45 more tokens nobody will see.

Both normal completion and cancellation need cleanup: stop accepting further output for the request, notify the engine, stop scheduling new work, and release cache references. Already-issued GPU work may not be interruptible at an arbitrary instruction, so cancellation needs a defined completion boundary. At the pinned version, [`generate` handles cancellation](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/async_llm.py#L763) by aborting the request; the [engine iteration](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/v1/engine/core.py#L647) also processes aborts received during execution.

Releasing a reference does not return memory to the operating system. Another request may still use the prefix, or an unused cached block may remain in a preallocated pool until reuse or eviction. Continue with the [cache lifecycle](../00-foundations/deep-dives/attention-kernels.en.md#cache-lifecycle) for that distinction.

## A slow first token or a long pause between tokens? {#latency-diagnosis}

<!-- path:step -->

<!-- path:result -->

Go back to the two-token answer. On the client's clock, time to first token (TTFT) is `156 − 0 = 156 ms` and inter-token latency (ITL) is `176 − 156 = 20 ms`. Cut only the queueing time from 80 ms to 20 ms. D and E now arrive at 96 ms and 116 ms. The answer starts and finishes 60 ms earlier, but the gap stays the same.

To locate a slowdown, time input preparation, queueing, computation through the first sample, and output handling and delivery for the same request. These intervals can overlap. Compute end-to-end P95 from individual requests' elapsed times, not by adding stage averages or stage P95s.

| Observation | First checks | An easy wrong turn |
| --- | --- | --- |
| TTFT rises under concurrency | Arrival rate, queues, KV capacity, preemption | Replacing the tokenizer without inspecting queueing |
| The answer starts promptly but streams unevenly | ITL distribution, long prefills, synchronization, network buffering | Reporting only aggregate tokens/s |
| Similar prompts remain slow | Actual token prefixes, adapters, replicas, reused positions | Treating text similarity as a cache hit |
| Low GPU activity, busy CPUs | Input processing, scheduling, serialization, multimodal preparation | Adding GPUs without examining CPU queues |
| Capacity stays occupied after cancellation | Request termination and cache references | Closing only the frontend connection |

Load generation matters too. In a fixed-concurrency test, a completed request is replaced by another; a slower service also receives replacements more slowly. With a fixed arrival rate, queues can keep growing. Both tests are useful, but their tail latencies are not directly interchangeable. Record lengths, arrival pattern, cold or warm caches, hardware, and versions. Report failures and timeouts separately.

### A small example: who benefits from waiting to batch? {#batching-wait}

R reaches an idle executor at time 0. Three more requests arrive at times 1, 2, and 3. To isolate the cost of waiting for a batch, treat each request as one indivisible computation rather than a stream of tokens. Assume the executor takes 4 time units for a single request or 6 for all four together. Batches can't overlap and we ignore other overhead. The units are arbitrary, not measured milliseconds.

| Scheduling choice | Execution intervals | Completion times for the four requests | First request's arrival-to-completion latency |
| --- | --- | --- | --- |
| Serve one at a time in arrival order, starting whenever idle | 0–4, 4–8, 8–12, 12–16 | 4, 8, 12, 16 | 0 waiting + 4 running = 4 |
| Wait for all four, then process them together | 3–9 | 9, 9, 9, 9 | 3 waiting + 6 running = 9 |

R's latency rises by 5 time units: 3 in the queue and `6 − 4 = 2` in extra execution time. The last request starts immediately instead of waiting until time 12. Its latency drops from `16 − 3 = 13` to `9 − 3 = 6`.

Count completions from time 0 until all four finish. Throughput rises from `4 / 16 = 0.25` to `4 / 9 ≈ 0.44` requests per time unit even though R finishes later. The denominator is 9, not 6, because the clock was running while the batch filled.

These are finite-window completion rates, not steady-state throughput or TTFT. A real service needn't wait for a full batch. Continuous batching can admit new requests at iteration boundaries before every answer has finished, as the lecture below shows. What if [200 requests are already ahead of R](../15-ai-infrastructure-and-distributed-systems/queues-and-failures.en.md#queue) when it arrives?

## Use the flow to choose a deployment {#serving-choices}

<!-- path:optional -->

Fitting model weights on one GPU does not establish that the GPU can serve your target concurrency. A [complete memory budget](../00-foundations/deep-dives/kv-cache-and-inference.en.md#inference-budget) includes weights, KV, and runtime headroom. Identify the resource you are short of before scaling. [vLLM and SGLang: several ways to use several GPUs](inference-frameworks.en.md#deployment-map) compares the benefits and costs of independent replicas, TP, PP, and prefill/decode separation, with an eight-GPU weight-storage example. For scheduling and scaling replicas across a cluster, see [Kubernetes and GPU clusters](../12-infra/kubernetes.en.md).

This is not a framework ranking. Start with a simple working deployment, measure quality, cost, and latency on representative traffic, and then decide whether another system layer is worth it. [Parallelism mechanics](distributed-training.en.md) explains partitioning; inference capacity and service behavior still need their own validation. The layers outside one engine, gateway, replica routing, scaling and releases, are in [From request to GPU: taking a model service apart](../15-ai-infrastructure-and-distributed-systems/serving-system.en.md).

## Where to enter the source code {#source-route}

<!-- path:optional -->

Start with two focused questions for [Stanford CS336 Lecture 10](https://github.com/stanford-cs336/lectures/blob/main/lecture_10.py):

- `throughput_and_latency()`: batch size versus latency under a bandwidth model with ideal overlap and no overhead—not an end-to-end latency prediction.
- `continuous_batching()`: admitting requests at iteration boundaries. Compare it with our budget table, without treating the lecture sketch as a version-specific scheduler.

Then move into the implementation. This note checks vLLM `10cc2f6`; source links use the full commit so later changes to main do not invalidate the explanation. Start with the [completion API handler](https://github.com/vllm-project/vllm/blob/10cc2f6ae2c9ba7cc5841ece95e27d0562aef1bf/vllm/entrypoints/openai/completion/serving.py), then follow `AsyncLLM.generate` → `EngineCore.step` → `Scheduler.schedule` → worker execution / sampling → output processor. Chat and speculative decoding introduce branches, so not every request follows the same call stack.

Async scheduling is on by default for compatible configurations at this commit (`AsyncScheduler` subclasses `Scheduler`). The CPU prepares the next step while the GPU runs the current one, so the two steps can overlap in a trace. Some pooling models, executors, or speculative-decoding configurations disable it. Check those conditions as well as the default setting.

We run the budget example and documentation checks, not a complete serving deployment of this version. No framework speedup is claimed. Reproducing performance also requires fixed models, hardware, engine settings, and request replay.
