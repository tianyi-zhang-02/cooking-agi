# Queues, capacity, and failures: when requests pile up

[中文](queues-and-failures.md) · **English**

Request R has a two-token answer: D and E. In the [original trace](../06-systems/llm-serving.en.md#request-trace), R joined the queue at 6 ms and waited 80 ms. The client received D at 156 ms and E at 176 ms. That's 170 ms from queue entry to the complete answer.

Now let R join the queue just as a traffic spike ends. There are 200 requests ahead of it and one second left to deliver the full answer. Should we let R wait, start another replica, or ask the client to retry?

## Define a successful request first {#slo}

<!-- path:step -->

Reject R now or let it time out in the queue. Either way the user gets no answer, and neither failure shows up on a latency chart for successful requests.

Our **service level indicator** (SLI) is the fraction of valid, in-scope requests in a measurement window that receive a complete, valid response by the agreed deadline. Count the final outcome of each user request once, regardless of retries. Overload rejections and timeouts count as failures. Track malformed inputs separately.

Set the service level objective (SLO) to 99.9%. With 2,000,000 eligible requests in the window, the allowed failure count is:

\[
B=2{,}000{,}000\times(1-0.999)=2{,}000.
\]

This is the example's request-based error budget. If 3,000 requests fail, success is 99.85%, exceeding the budget by 1,000 failures. It does not directly translate into minutes of downtime because traffic varies over time. [Google SRE's SLO guidance](https://sre.google/workbook/implementing-slos/) explains defining indicators and objectives around user-visible outcomes.

If the stream breaks after D, the response is incomplete even with an HTTP 200. An empty answer fails too. Receiving both D and E doesn't establish that the answer is correct. Track availability, timely completion, and model quality separately. Complex tasks may need their own evaluation of factual accuracy.

## Why does R wait two seconds when the queue takes ten to drain? {#queue}

<!-- path:step -->

How did 200 requests get ahead of R? Use a fluid approximation with equal work per request and a fixed service capacity of 100 requests per second. For now, admit everyone and leave expired requests in the queue. Start with an empty queue and let 120 requests arrive per second for ten seconds. The backlog reaches:

\[
Q=(120-100)\times10=200.
\]

<!-- path:result -->

R joins just as arrivals fall to 80 per second. In a first-in, first-out (FIFO) queue, new arrivals go behind R. The number ahead of R falls by 100 per second, so R waits about \(200/100=2\) seconds. Queueing alone takes longer than the one second left.

But for every 100 requests that leave the queue, 80 more join. At a net decrease of just 20 per second, the drain time is:

\[
t_{\rm drain}=\frac{200}{100-80}=10\ \mathrm{s}.
\]

| Time since traffic dropped | Still ahead of R | Total backlog |
| --- | ---: | ---: |
| 1 s: R's deadline | 200 − 100 = 100 | 200 − 20 = 180 |
| 2 s: R's turn | 0 | 200 − 2 × 20 = 160 |
| 10 s: queue empty | R has already left the queue | 0 |

The 160 still waiting when R gets a turn are the arrivals from those two seconds. R marks a position in the continuous flow; we don't add an extra request to the arrival count. Real traffic varies in timing and length, and services batch requests. This table can't predict p99 or size a GPU cluster.

Now consider a separate system in steady state. [Little's law](https://www.mit.edu/course/other/urban_or_book/www/book/chapter4/4.4.html) relates the average number of in-flight requests \(L\), the effective arrival rate \(\lambda\), and the average time in the system \(W\):

\[
L=\lambda W.
\]

At a steady 80 arrivals per second and a mean stay of 0.25 seconds, the average number in flight is \(80\times0.25=20\). That includes both waiting and active requests. It isn't the backlog in the burst example or the GPU batch size. Use the same boundaries and counting rules for all three quantities. Steady-state averages don't apply to a queue that keeps growing under sustained overload.

## How much capacity should scaling leave unused? {#autoscale}

<!-- path:step -->

Return to the peak of 120 requests per second. Suppose each replica can handle 50 requests per second within the latency target on a fixed, representative workload. With traffic evenly split, two replicas give us the 100 requests per second we started with. If we plan for 80% of capacity, we can assign 40 requests per second to each replica. We need:

\[
n=\left\lceil\frac{120}{0.8\times50}\right\rceil=3.
\]

The 80% target is an illustrative choice, not a universal optimum. Three replicas provide 150 requests per second in total, but losing one leaves 100—below demand. To preserve the same headroom after losing one replica, provision four equivalent replicas, placed so the assumed failure really is isolated.

What if we start scaling the moment the spike begins? R joins the queue 10 seconds in and expires a second later. With two minutes to load weights and warm up, the new replica won't be ready until 120 seconds in. Reserve capacity ahead of predictable spikes. When scaling can't catch up in time, bound the queue and factor the remaining time into admission control.

| Signal | What it helps reveal | What it can miss |
| --- | --- | --- |
| GPU utilization | Whether computation is busy | High utilization says little about acceptable waiting; low utilization may mean communication stalls |
| Queue length and oldest-request age | Backlog and endangered deadlines | Different lengths require different amounts of work |
| KV occupancy and preemption | Memory limiting admission or uninterrupted execution | Architecture, precision, and prefix reuse change costs |
| Completions per second, time to first token (TTFT), and inter-token latency (ITL) | Delivered work and user experience | Completed-only statistics exclude timeouts and rejections |

[Kubernetes HPA](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) adjusts replicas using resource or custom metrics in a periodic control process; it does not create ready capacity instantly. The scaling unit must match deployment: a model-parallel worker group needs joint readiness, not one process mistaken for a complete replica.

## How can retries amplify a small failure? {#retry}

<!-- path:step -->

Retrying R immediately after an overload rejection won't shorten the queue. Suppose the client, gateway, and downstream call each allow up to three attempts, including the first. If every layer uses all three attempts on every call, a single user operation can trigger:

\[
3\times3\times3=27
\]

attempts at the lowest layer. That's an upper bound, not an average retry rate. R counts once in the SLI denominator, yet the downstream service may face 27 attempts. That extra work can prolong an overload.

Share one retry budget across the call chain, limiting both attempt count and elapsed time. Backoff and jitter spread attempts out, but they don't extend R's deadline. Stop explicitly when there's too little time left. [Google SRE's overload chapter](https://sre.google/sre-book/handling-overload/) covers overload handling and degradation.

What if the stream breaks after the user sees D? A fresh generation might not even start with D. Don't silently append the new continuation to the old prefix. Resume with an explicit recovery protocol or report the interruption. Tool writes and other side effects need appropriate idempotency handling. Reusing a request ID alone doesn't guarantee downstream deduplication.

## What should survive a failure? {#failure}

<!-- path:step -->

| Failure or pressure | Possible response | Condition that must remain true |
| --- | --- | --- |
| A request can no longer meet its deadline | Reject or cancel early; release downstream resources | Count the failure; distinguish retryable and permanent errors |
| Feature-service timeout | Evaluated missing-value behavior or a fallback model | Do not bypass authorization, eligibility, or safety rules |
| Parallel worker failure | Stop the affected group, rebuild, or redirect new requests | Do not promise seamless continuation of existing KV without a recovery protocol |
| New release not warmed up | Keep the previous version serving | Process liveness is not serving readiness |
| A hot prefix overloads one replica | Reduce affinity and send some traffic elsewhere | Compare lower cache hits with reduced waiting, not one metric alone |
| Slow checkpoint writes | Investigate storage, frequency, and asynchronous saving | Async writes must represent a consistent snapshot; incomplete files are not recovery points |

Graceful degradation needs an explicit quality expectation. What is lost by using a smaller model, fewer candidates, or older but still permitted data? After recovery, how do you know users no longer receive fallback output? Track fallback rate and quality separately rather than hiding them inside overall success.

## Check the design with a small program {#exercise}

<!-- path:optional -->

Run from the repository root; the site test requires Python 3.11 or newer:

```bash
python3 15-ai-infrastructure-and-distributed-systems/code/capacity_checks.py
python3 -m unittest discover -s site/tests -p 'test_public_learning_routes.py'
```

It reproduces the 200-request backlog, ten-second drain, three capacity replicas plus one failure reserve, and the previous chapter's KV and token-weighted loss examples. It does not contact external services or incur cloud charges.

Change three conditions yourself:

1. Keep recovery-period arrivals at 100 per second. The queue neither grows nor drains; the calculation must not invent a finite recovery time.
2. Increase input length from 2,048 to 8,192 tokens. Recompute KV, then remeasure per-replica capacity rather than preserving the old 50-requests-per-second assumption.
3. Cancel a queued request. A real implementation should reduce waiting work and subsequent computation; this fluid model has no cancellation events, so test that separately with request IDs in a discrete-event model.

On the design diagram, mark where R waits and who checks the deadline, releases state, and triggers scaling. Trace R once more: with a two-second wait and only one second left, who can stop R early, count the failure, and prevent further downstream work?
