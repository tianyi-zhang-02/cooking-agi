# Why does a short request spend so long waiting?

**English** · [中文](serving-bench.md)

One user uploads a long document; another asks a short question. Both say the model is slow, but they may mean different things: work has not started, the input takes time to process, or generation has started with long gaps between tokens.

This project builds **an inspectable scheduling experiment**: compare serial processing with chunked prefill, then add cancellation, deadlines, and capacity limits. It runs no GPU and does not reproduce vLLM. Understand queues and budgets first, then measure a real service.

You need Python, lists, and basic state machines. Start with the [system map](#flow), [run the fixture](#run), then see [how to transfer the experiment](#real-stack). Code: [serving_queue.py](../learn/assets/model-labs/serving_queue.py).

## Where does the scheduler sit? {#flow}

<!-- path:step -->

<figure class="model-flow" lang="en">
<ol>
<li><span class="model-flow__step">Service entry</span><strong>Request → queue</strong><p>Keep the request ID, arrival time, and deadline. Check for an active slot and sufficient capacity.</p><code>waiting → active / rejected</code></li>
<li><span class="model-flow__step">Each iteration</span><strong>Budget → prefill / decode</strong><p>Handle cancellation and expiry, allocate decode work first, then use the remaining budget for inputs.</p><code>active → prefill / decode</code></li>
<li><span class="model-flow__step">Delivery and cleanup</span><strong>Output → released capacity</strong><p>Record first-token and completion times. Completion, cancellation, and expiry release reservations.</p><code>completed / cancelled / expired</code></li>
</ol>
<figcaption>The scheduling loop repeats. A real service also needs authentication, model execution, and streaming connections; this experiment advances request states and counters without running a model.</figcaption>
</figure>

| Stage | This experiment | A real service also needs |
| --- | --- | --- |
| Entry | Read arrivals and input/output lengths | HTTP, authentication, tokenization, size limits |
| Admission | Check active count and reserved capacity | Bounded queues, tenant quotas, overload rejection |
| Scheduling | Allocate work for one round | Fairness, priorities, prefix reuse, preemption |
| Execution | Advance counters only | Actual forward passes, kernels, communication |
| Completion | Release reservations on cancel, expiry, or finish | Disconnect propagation, worker acknowledgement, cleanup |
| Observation | Per-round traces and per-request times | Client/server timestamps, tracing, alerts |

This implements an explanatory model of the middle stages. Naming an action `decode` does not mean it measures H200 decode performance.

## Define the simulation's clock {#model}

<!-- path:step -->

One round is a **tick** with a budget of 4 token-units. The serial policy can spend all 4 on a single prompt. The chunked policy gives each active decoder 1 unit first, then spends what remains on prefill, up to 2 tokens per request. The comparison changes both concurrency and chunk size.

For this exercise, one prefill token and one decode token each cost one unit. Real GPU costs differ, and batch cost is not linear. **Ticks cannot be converted into milliseconds or used to rank frameworks.**

Two more simplifications:

- Requests are ordered by `arrival, id`, with IDs breaking simultaneous-arrival ties. This is not a production fairness policy.
- Admission reserves `prompt_tokens + output_tokens` until termination. This is conservative capacity accounting, not real PagedAttention block allocation.

When prefill finishes at the end of a round, the first output token arrives in the next round. Real engines can sample the first token from the final prefill logits, so absolute TTFT here does not mirror their implementation.

## Run the default requests {#run}

<!-- path:step -->

[Download the lab files](../learn/assets/model-labs.zip), unzip them, and run the command from the extracted folder:

```bash
python3 run_lab.py serving --output /tmp/serving-01
```

| Request | Arrival tick | Input / output tokens | Additional condition |
| --- | --- | --- | --- |
| long | 0 | 12 / 4 | Long input |
| short-a | 1 | 2 / 2 | Short input |
| short-b | 2 | 2 / 2 | Later arrival |
| cancel | 1 | 6 / 4 | Cancel at tick 4 |

Serial processing allows one active request. Chunked processing allows three, with reserved KV capacity of 32. Both receive the same workload. Outputs include `report.json`, `serial-trace.jsonl`, and `chunked-trace.jsonl`.

The local run produces:

| Request | Serial TTFT / total latency | Chunked TTFT / total latency |
| --- | --- | --- |
| long | 4 / 7 ticks | 7 / 10 ticks |
| short-a | 8 / 9 ticks | 5 / 6 ticks |
| short-b | 10 / 11 ticks | 6 / 7 ticks |
| cancel | No output; cancelled after 3 ticks | No output; cancelled after 3 ticks |

Check `long` by hand. In serial mode, 12 input tokens take 3 rounds. Output starts in round 4 and ends in round 7. In chunked mode the prompt gets 2 tokens per round, so it takes 6 rounds and the outputs run from round 7 through round 10. These are elapsed rounds since arrival, not zero-based tick IDs.

**The short requests improve; the long request gets slower.** That is the tradeoff to explain, not “batching makes every request faster.” Chunked processing also spends work on input that is subsequently cancelled. Whether this is worthwhile depends on traffic and service objectives.

## What happens within one round? {#trace}

<!-- path:step -->

The chunked policy follows this order:

1. Apply cancellation and deadlines to arrived requests, releasing reservations.
2. Admit waiting requests that fit; an impossible request must not block everyone behind it.
3. Generate one token for each active request whose prefill is complete.
4. Spend remaining budget on prefill, capped by the per-request chunk.
5. Record actions. Requests completed this round no longer occupy capacity at the next admission round.

In the default trace, cancellation at tick 4 frees space for short-b. Find its `admit` event and verify cancel never receives another `prefill` or `decode` action.

Removing a loading indicator while the worker continues computing is not real cancellation. Request identity must propagate across the gateway, scheduler, and execution path, or the service may keep spending resources after the user leaves.

## Do not report only successful-request averages {#metrics}

<!-- path:step -->

TTFT here starts at **arrival**, not when a queued request finally gets selected. The report preserves arrival, admitted, first_token, and finished for every request.

| Metric | Question | Common misreading |
| --- | --- | --- |
| TTFT | How soon does output start? | Excluding queues makes it look better |
| Completed-request latency | How long until the entire answer arrives? | Different output lengths confound comparisons |
| Completed / cancelled / expired / rejected counts | How much work was delivered? | Success-only reporting hides failure |
| Peak reserved capacity | Which limit blocks admission? | These are token counts, not memory bytes |
| Prefill / decode actions per round | Where did budget go? | This is not GPU utilization or SM occupancy |

Both defaults complete 3/4 requests; one is deliberately cancelled. Reported p95 uses completed requests and nearest-rank. **With three completions, p95 is simply the maximum**, not a reliable production tail estimate. Inspect individual outcomes before scaling to enough samples for quantiles.

A real service also needs token-gap, client connection, and end-to-end error measurements. Compare boundaries with [vLLM's metrics design](https://docs.vllm.ai/en/latest/design/metrics/) and record where each clock starts and stops.

**Four more completions. Why hold the release?** Use the event assistant’s millisecond logs here, not the simulator’s ticks. Replay the same 100 arrivals for each configuration over ten seconds. A request must finish in the window, answer correctly, emit its first token within 150 ms and keep every subsequent gap at or below 50 ms.

<!-- widget:event-case -->

The old configuration finished 94 requests and 88 passed. The new one finished 98 and 80 passed. Separate unfinished requests from completions that missed a target: 6 and 6 before, 2 and 18 after. **Four fewer unfinished requests came with twelve more misses among completed ones.**

<!-- path:result -->

The new system finishes 9.8 requests per second, but its goodput is just 8.0. Holding everything else fixed, rescuing eight misses would only tie the original 8.8. It takes a ninth to pull ahead.

Agree on where the clock starts, too. The correct “Thu 6 pm” took 140 ms from queue entry to emission but 156 ms from the phone’s request to its first paint. We use engine timings here. For a user-facing target, rescore both runs from client logs rather than adjusting just this reply.

## Predict before changing a parameter {#experiments}

<!-- path:optional -->

Copy the default `input.json`, edit it, and run with `--input` and a fresh output directory:

```bash
python3 run_lab.py serving \
  --input /tmp/serving-01/input-edited.json --output /tmp/serving-02
```

| Change | Observe | Why it matters |
| --- | --- | --- |
| Reduce `kv_capacity` from 32 to 16 | Admission times and peak reservation | Raising max_active alone does not add capacity |
| Set `prefill_chunk` to 1 or 4 | TTFT for long and short requests separately | Chunk size reallocates waiting |
| Give long `deadline: 3` | Work stops and capacity is released | A timeout is not a successful empty answer |
| Remove cancellation | Other requests' queues and completion times | Cancelled work also affects other users |
| Make one request exceed capacity | Rejection without blocking later requests | Avoid unsatisfiable head-of-line waits |

The lab requires `max_active <= token_budget` so every decode request can receive one unit per round. Inputs violating this teaching assumption are rejected; production schedulers need not impose it.

## Moving to vLLM or SGLang {#real-stack}

<!-- path:step -->

Do not multiply ticks by an estimated constant. Transfer the **measurement and comparison method** and measure again:

| Conditions to control | Artifacts to retain |
| --- | --- |
| Model revision, tokenizer, dtype, framework version | Full launch configuration and environment |
| Input lengths, output caps, arrival rates | Request traces, not only equal-length prompts |
| Warmup and measurement interval | Which requests were excluded from statistics |
| Prefix reuse and cache state | Separate cold and warm-cache results |
| Timeout, cancellation, and error rules | Every request outcome, not only successful answers |
| Increasing concurrency / arrival rate | TTFT, token-gap, throughput, memory, error curves |

vLLM's chunked prefill splits long inputs, prioritizes decode, and uses remaining token budget for prefill. Defaults and restrictions evolve; check the [official tuning documentation](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill) against the version and arguments you launch. This lab borrows the tradeoff, not the engine's execution or cache implementation.

Continue with the [vLLM / SGLang stack breakdown](../06-systems/inference-frameworks.en.md): API, scheduler, KV manager, model runner, and kernels. Control the workload before comparing engines; changes in quantization, output length, or cache hits are not all scheduler improvements.

## Deliver more than one throughput number {#handoff}

Retain the request input, every outcome, traces, configuration, and capacity checks. Explaining why a short request waited eight ticks—and what cancellation released—is more useful than an isolated speedup claim.

```bash
python3 -m unittest test_serving_queue
```

This stage includes no HTTP serving, GPU benchmark, autoscaling, or cross-machine KV transfer. Next, use the [inference service design exercise](queues-and-failures.en.md) to add admission and overload policies, then test a small deployment with a real engine.
