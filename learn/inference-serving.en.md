# Inference and serving prep

[中文](inference-serving.md) · **English**

“When does registration close?” The event assistant answers **Thu 6 pm**. It takes a while to see “Thu,” then there’s another pause before “pm.” Do the two delays have the same cause?

[Follow this request through six experiments](../06-systems/runtime-reading/prefill-decode.en.md#event-case), from the first token to what happens when a second person asks about the same event.

## Three tokens, how many decode passes? {#trace}

Count six tokens for the prompt and three for the answer. A real tokenizer may split them differently.

<div class="route-plain-tokens" markdown="1">

- Prompt, positions 1–6: `notice / Thu / 6 / pm / question / answer:`
- Output, positions 7–9: `Thu / 6 / pm`

</div>

Start with an empty cache and stop after three tokens of ordinary autoregressive generation. **Is the new “Thu” cached as soon as it appears?**

<!-- widget:route-decode -->

<details markdown="1">
<summary>Nine positions in the exchange. Why only eight in the cache?</summary>

<div class="compact-table" markdown="1">

| Read | Emit | Cached |
| --- | --- | --- |
| Six inputs | Thu | 6 |
| Thu | 6 | 7 |
| 6 | pm | 8 |

</div>

Prefill reads the six prompt tokens and gives us a distribution for the first answer token. We can send “Thu” as soon as we select it. The only “Thu” in the cache so far is the one in the notice.

The next decode pass reads the newly generated “Thu” and writes its keys and values to the KV cache. That same pass gives us the distribution we use to select “6.”

That’s one prefill and **two decode passes**. We selected “pm” but never fed it back in. If we need the model to produce an end-of-sequence token (EOS) next, we feed in “pm” for one more decode pass. The cache grows to nine positions.

</details>

[Trace the first token](../06-systems/runtime-reading/prefill-decode.en.md#token-trace) · [Try a different prompt](self-check.en.md#practice-note-d24759ce7a0b2fcb)

## How much GPU memory does it need? {#memory}

Stop after the answer, with eight positions cached. Assume 32 layers, 32 query heads, eight KV heads and 128 dimensions per head. Both K and V use BF16, two bytes per value. Count retained KV data only, excluding weights and temporary buffers.

Write a function to size this request. Then replace the notice with the entire event handbook. **At 4096 cached positions per request, how many requests fit in 10 GiB reserved for KV?**

<details markdown="1">
<summary>Do we multiply by 32 heads or eight?</summary>

With grouped-query attention (GQA), four query heads share one set of keys and values here. The cache stores only the eight KV heads. Across all layers, one position costs:

32 layers × 2 arrays (K, V) × 8 heads × 128 dimensions × 2 bytes = **131,072 bytes, or 128 KiB**.

```python
def kv_bytes(positions, kv_heads=8):
    layers, head_dim, bytes_per_value = 32, 128, 2
    return positions * layers * 2 * kv_heads * head_dim * bytes_per_value

budget = 10 * 1024**3
print(kv_bytes(8) // 1024**2)
print(budget // kv_bytes(4096))
print(budget // kv_bytes(4096, kv_heads=32))
```

Eight positions use **1 MiB**. At 4096 positions, each request takes 512 MiB, so **20 requests** fit in 10 GiB under ideal conditions. Switch to multi-head attention (MHA) with 32 independent KV heads and each request takes 2 GiB. Only **five** fit.

That’s a snapshot. Without shared prefixes, those 20 requests leave no space for even one more position on the next decode pass. When admitting requests, allow for growing outputs and partially filled cache blocks.

</details>

[See the cache grow](../00-foundations/deep-dives/kv-cache-and-inference.en.md#start-with-three-input-tokens) · [Size a service](../15-ai-infrastructure-and-distributed-systems/serving-system.en.md#memory) · [Check when a token enters the cache](self-check.en.md#practice-note-104578e73bab6ed8)

## A second request arrives. Who goes first? {#scheduling}

Back to the short notice. A has just received “Thu” and needs two more decode passes. B arrives with a six-token prompt. Assume no cache reuse yet.

From now on we can read four positions per round. B can spread its prompt over several rounds (chunked prefill). A can advance by at most one token per round. Try reserving one slot for A each round. Then try giving B as many slots as possible and A whatever is left.

**If A waits a round, does B start streaming any sooner?** Try six tokens for B, then four.

<!-- widget:route-schedule -->

<details markdown="1">
<summary>Compare the schedules round by round</summary>

Each cell counts positions read for A and B in that round. B starts with six. Track A through its final token and B only through its first, ignoring B’s later decode passes.

<div class="compact-table" markdown="1">

| Round | Save 1 for A | B first |
| --- | --- | --- |
| 1 | A 1, B 3 | A 0, B 4 |
| 2 | A 1, B 3 | A 1, B 2 |
| 3 | A done | A 1 |

</div>

Whether B reads 3 + 3 or 4 + 2, it emits its first token in round 2. Only A feels the difference: “6” arrives in round 1 on the left and round 2 on the right. Continuous batching lets the scheduler reconsider who runs together every round.

**With four tokens for B**, giving it the whole first round gets its first token out immediately. Reserving a slot for A pushes B’s first token to round 2. Now there’s a real tradeoff between starting a new stream quickly and keeping an existing one smooth. Rounds may take different amounts of time, so check a real trace before claiming a latency win.

</details>

[Follow the scheduler’s token budget](../06-systems/llm-serving.en.md#token-budget) · [Try a batching problem](self-check.en.md#practice-note-35de407992e18a0f)

## Can we read the notice just once? {#prefix}

Go back to B’s six-token prompt. A and B start with `notice / Thu / 6 / pm` and differ at position 5. They use the same model, tokenizer and cache settings. A’s prefix is still in GPU memory. Divide [that cache](#memory) into two-token blocks. Only complete blocks can be reused.

Schedule the first round again. **Can A keep streaming while B gets its first token?** If B’s notice says Wednesday, can it still reuse “6 pm”?

<details markdown="1">
<summary>Why two cache hits can turn into zero</summary>

Prefix caching saves two blocks, or four tokens of prefill. B needs two more positions and A needs one. Three fits the budget of four, so **A gets “6” and B gets its first token in round 1**. Try two unread tokens for B in the [scheduler](#scheduling).

Change Thursday to Wednesday and only the first position matches. That’s not even one full block. The words “6 pm” still match, but their deeper representations may already depend on the date. You can’t skip over the mismatch and reuse that suffix on its own.

If B cancels, stop scheduling it and release its references to the blocks. Keep any shared blocks A still needs. A replay of the same notice can hit the cache repeatedly, so report cold and warm runs separately.

</details>

[Compare how two engines reuse prefixes](../06-systems/inference-frameworks.en.md#prefix) · [Trace cancellation and cleanup](../06-systems/llm-serving.en.md#request-lifecycle)

## Where did the user wait? {#latency}

Here’s one server trace for A. Leave network and display buffering out for now.

<div class="compact-table" markdown="1">

| Time | Event | Gap |
| --- | --- | --- |
| 0 ms | Request arrives | — |
| 80 ms | Prefill starts | 80 ms |
| 140 ms | Send “Thu” | 60 ms |
| 160 ms | Send “6” | 20 ms |
| 200 ms | Send “pm” | 40 ms |

</div>

Calculate time to first token (TTFT), the two inter-token latencies (ITL) and total time. **If we halve the 60 ms spent on prefill, do we halve the wait for the first token?**

<details markdown="1">
<summary>Which 80 ms stay exactly the same?</summary>

The first token took **140 ms**: 80 ms in the queue plus 60 ms from the start of prefill to emission. The next gaps were 20 and 40 ms, averaging 30 ms. Total time was 140 + 20 + 40 = **200 ms**. The average hides the longer pause before “pm.”

With the same queue time, the first token now arrives at 80 + 30 = **110 ms**, just 30 ms sooner. To investigate queuing, compare the same input under light and heavy load. For the later pause, check whether a long prefill joined the batch or the batch suddenly grew. Five timestamps alone can’t prove either cause.

If the server sends on time but the phone displays the whole sentence at once, record when the client receives and renders each chunk. Compare the two traces to locate buffering.

</details>

[Diagnose latency](../06-systems/llm-serving.en.md#latency-diagnosis) · [Read the simulator metrics](../15-ai-infrastructure-and-distributed-systems/serving-bench.en.md#metrics) · [Calculate total time](self-check.en.md#practice-note-eac9af3810165227)

## Would you ship the faster version? {#benchmark}

Replay the same 100 requests at the same arrival times for ten seconds per configuration. A pass requires a correct answer, TTFT at most 150 ms and **every** token gap at most 50 ms. A’s answer just passed all three tests.

<div class="compact-table" markdown="1">

| In 10 seconds | Old | New |
| --- | --- | --- |
| Completed | 94 | 98 |
| Of those, passed | 88 | 80 |

</div>

Which configuration finishes more requests per second? Which delivers more acceptable answers per second? How would you make this a fair comparison between vLLM and SGLang?

<details markdown="1">
<summary>Four more completions, eight fewer passes. How?</summary>

The old version left six unfinished and completed six that missed the target. The new version left just two unfinished, but 18 completed requests missed the target. That’s 12 more misses among completed requests.

Throughput rose from 9.4 to 9.8 requests per second. Goodput fell from **8.8 to 8.0**. Count all 100 attempts in the denominator and the pass rates are 88% and 80%. With this target, hold off on a full rollout.

To compare engines, fix the hardware, model weights and precision. Replay the same arrival times, inputs, sampling settings and output caps. Record actual output lengths. Separate cold and warm caches, then compare TTFT, token gaps, timeouts and errors for short and long requests. Repeat the runs. These practice numbers don’t rank the engines.

If the new version struggles only when long notices join the batch, change just the prefill chunk size and rerun. Look for a consistent gain in goodput without a meaningful regression in either length group. Try a small traffic share first, with timeout and error thresholds for rolling back.

</details>

[Plan an engine comparison](../06-systems/inference-frameworks.en.md#benchmark) · [Run a scheduling simulation](../15-ai-infrastructure-and-distributed-systems/serving-bench.en.md#run)

**Rehearse without looking:** How did the first token get out? Why might A pause when B arrives? What would you change, and how would you [verify](#benchmark) that users spent less time waiting?

If the answer comes quickly but says Friday instead of Thursday, [trace the wrong date](llm-interview.en.md) back to its source.
