# Inference and serving prep

[中文](inference-serving.md) · **English**

“When does registration close?” The community assistant replies **Thu 6 pm**. The user says it took forever. Were they waiting for the first word or the rest of the answer?

Trace one request on paper, then add a second user. Predict what happens before opening each answer. By the end, you should be able to explain **why you might hold back a release that handles more requests per second.**

Jump to [memory sizing](#memory), [scheduling](#scheduling) or [benchmarking](#benchmark).

## How many decode passes for three tokens? {#trace}

Represent the prompt as six tokens: `notice / Thu / 6 / pm / question / answer:`. Generate `Thu / 6 / pm` in that order. This is a counting exercise, not a prediction about a real tokenizer.

Start with an empty cache. Use ordinary autoregressive generation and stop after three output tokens. Draw three columns: **what goes in, what appears on screen, and how many positions are cached**.

<details markdown="1">
<summary>Nine positions in the conversation. How many in the cache?</summary>

<div class="compact-table" markdown="1">

| Input | Output | Cached positions |
| --- | --- | --- |
| Six tokens | Thu | 6 |
| Thu | 6 | 7 |
| 6 | pm | 8 |

</div>

Prefill already gives us a distribution for the first answer token. As soon as we select “Thu”, we can send it to the user. Its keys and values enter the KV cache only when the model reads “Thu” on the next decode pass.

That’s one prefill and **two decode passes**. We selected “pm” but never fed it back in. Change the stopping rule: if the model must produce an end-of-sequence token (EOS) next, we feed in “pm” for one more decode pass. The cache grows to nine positions.

</details>

[Trace the first token](../06-systems/runtime-reading/prefill-decode.en.md#token-trace) · [Try a different prompt](self-check.en.md#practice-note-d24759ce7a0b2fcb)

## How much GPU memory does that take? {#memory}

How many bytes would those eight positions take in a model with 32 layers, 32 query heads, eight KV heads and 128 dimensions per head? Keys and values both use BF16, two bytes per element. Count only the stored KV data, not weights or workspace.

Write a function for this request. Now replace the short notice with a whole handbook. **Each request has 4,096 positions cached. How many fit in a 10 GiB budget reserved for KV data?**

<details markdown="1">
<summary>Do we multiply by 32 heads or eight?</summary>

With grouped-query attention (GQA), four query heads share each set of keys and values here. We only store the eight KV heads. One position across all layers costs:

32 layers × 2 tensors (K and V) × 8 heads × 128 dimensions × 2 bytes = **131,072 bytes, or 128 KiB**.

```python
def kv_bytes(positions, kv_heads=8):
    layers, head_dim, bytes_per_value = 32, 128, 2
    return positions * layers * 2 * kv_heads * head_dim * bytes_per_value

budget = 10 * 1024**3
print(kv_bytes(8) // 1024**2)
print(budget // kv_bytes(4096))
print(budget // kv_bytes(4096, kv_heads=32))
```

Eight positions cost **1 MiB**. At 4,096 positions per request, each costs 512 MiB. The ideal upper bound is **20 requests**. Switch to multi-head attention (MHA) with 32 independent KV heads and each costs 2 GiB. Only **five** fit.

That’s a snapshot. With no sharing, 20 requests would fill the budget and leave no room for even one more position on the next decode pass. Admission decisions need headroom for longer answers and partially filled blocks.

</details>

[See the cache grow](../00-foundations/deep-dives/kv-cache-and-inference.en.md#start-with-three-input-tokens) · [Size a service](../15-ai-infrastructure-and-distributed-systems/serving-system.en.md#memory) · [Check when a token enters the cache](self-check.en.md#practice-note-104578e73bab6ed8)

## Who goes first when another request arrives? {#scheduling}

Back to the short notice. A just saw “Thu” and needs two more decode passes. B arrives with a six-token prompt. Assume no cache reuse yet. Each round can process four input positions in total. B can split prefill across rounds (chunked prefill). Each decoding request can advance at most once per round.

Sketch two schedules. In one, reserve a slot for A each round. In the other, fill B’s prompt first and give A a slot if one is left. **Does B see the first token sooner? Does A stall?**

<details markdown="1">
<summary>Giving B four slots up front doesn’t save it a round</summary>

Each cell counts the positions read for A and B in that round. Track A until it finishes and B until its first output.

<div class="compact-table" markdown="1">

| Round | A first | B first |
| --- | --- | --- |
| 1 | A: 1, B: 3 | A: 0, B: 4 |
| 2 | A: 1, B: 3 | A: 1, B: 2 |
| 3 | A done | A: 1 more |

</div>

Either way, B finishes reading six positions and emits the first token in round 2. But prioritizing B delays A’s “6” by one round. Revisiting which requests run together at each iteration is the idea behind continuous batching.

**Now shorten B’s prompt to four tokens.** Prioritizing B gets its first token out in round 1. Reserving a slot for A pushes that to round 2. Which matters more here, starting quickly or keeping the stream smooth? Rounds can take different amounts of time, so check a real trace before claiming a latency win.

</details>

[Follow the scheduler’s token budget](../06-systems/llm-serving.en.md#token-budget) · [Try a batching problem](self-check.en.md#practice-note-35de407992e18a0f)

## Can we read the same notice just once? {#prefix}

A and B start with `notice / Thu / 6 / pm`. Their questions differ at position 5. Assume the same model, tokenization and cache settings. A’s prefix is still resident. The engine reuses only full blocks of two positions each.

Schedule round 1 again. **Can A keep streaming while B gets its first word?** If B’s notice changes to Wednesday, can we still reuse the “6 pm” that follows?

<details markdown="1">
<summary>After two block hits, what’s left for B?</summary>

Prefix caching saves four positions of prefill. B needs only two more inputs. Add one for A and we’ve used three of four slots. **A gets “6” and B gets its first token in round 1.**

Change the day and position 2 differs. One shared position isn’t enough for a full block. The words “6 pm” still match, but their deeper representations can depend on the earlier date. We can’t skip the mismatch and reuse the suffix on its own.

If B cancels, stop scheduling it and release its references. Don’t free shared blocks that A is still using. When benchmarking repeated notices, report cold runs separately from prefix hits.

</details>

[Compare how two engines reuse prefixes](../06-systems/inference-frameworks.en.md#prefix) · [Trace cancellation and cleanup](../06-systems/llm-serving.en.md#request-lifecycle)

## Where did the user wait? {#latency}

Here’s one trace for A on a single clock. The request arrives at 0 ms. Prefill starts at 80 ms. The service sends “Thu” at 140 ms, “6” at 160 ms and “pm” at 200 ms. Ignore network and UI buffering for now.

Calculate time to first token (TTFT), both inter-token latencies (ITLs) and total time. **If you halve the 60 ms spent getting from prefill start to first output, does the first token arrive twice as fast?**

<details markdown="1">
<summary>Separate the queue from the work</summary>

The first word took **140 ms**: 80 ms waiting and 60 ms from the start of processing to the first send. The gaps were 20 and 40 ms, averaging 30 ms. Total time was 140 + 20 + 40 = **200 ms**. The average hides the longer pause before “pm”.

Holding everything else fixed, the first token now arrives at 80 + 30 = **110 ms**, just 30 ms earlier. For a queueing problem, replay the same inputs under light and heavy load. For a mid-answer pause, inspect that iteration for a long prefill or a sudden jump in batch size.

Did the service send each token promptly while the whole answer appeared at once on the phone? Record when the client received and rendered each chunk. The server trace can’t tell you where the client buffered it.

</details>

[Diagnose latency](../06-systems/llm-serving.en.md#latency-diagnosis) · [Read the simulator metrics](../15-ai-infrastructure-and-distributed-systems/serving-bench.en.md#metrics) · [Calculate total time](self-check.en.md#practice-note-eac9af3810165227)

## Would you ship the higher-throughput version? {#benchmark}

Replay the same 100 requests against two configurations for 10 seconds each. Within that window the baseline finishes 94 requests and 88 meet the target. The candidate finishes 98 and 80 meet it. A pass requires a correct answer, a first token within 150 ms and no gap over 50 ms.

Which version finishes more requests per second? Which serves more users well? **If you were comparing vLLM and SGLang, how would you make this a fair test?**

<details markdown="1">
<summary>Make a release decision. What would change your mind?</summary>

Throughput rises from 9.4 to 9.8 completions per second. Goodput, the rate of answers meeting the target, falls from **8.8 to 8.0 per second**. On that objective, hold the rollout. Keep all 100 arrivals in the denominator for the pass rates of 88% and 80%, including unfinished requests.

Hold hardware, model weights and precision fixed. Replay the same arrivals, inputs, sampling settings and output limits. Log actual output lengths. Separate cold and warm runs, then break down first-token times, gaps, timeouts and errors by request length. Repeat the runs. These practice numbers don’t rank real engines.

If the candidate only struggles when long notices enter the batch, change just the prefill chunk size and rerun. Look for consistent gains in goodput without material regressions for either length group. Then try a small share of traffic with explicit timeout and error thresholds for rollback.

</details>

[Plan an engine comparison](../06-systems/inference-frameworks.en.md#benchmark) · [Run a scheduling simulation](../15-ai-infrastructure-and-distributed-systems/serving-bench.en.md#run)

**Close the answers and rehearse:** How did the first token get out? What resources did B need? What did you change, and how would you know the user spent less time waiting?

If the answer is fast but the assistant says Friday instead of Thursday, follow the [LLM interview guide](llm-interview.en.md) to find where the date went wrong.
