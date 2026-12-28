# Distributed training: how are data, state, and computation divided?

[中文](distributed-training.md) · **English**

> Last reviewed: 2026-10 · Prerequisites: [one training step](../00-foundations/deep-dives/training-step.en.md), [precision and memory](../00-foundations/deep-dives/precision-and-memory.en.md)

At the end of term, four teachers grade a stack of exam papers, four questions each. One way to split the work is for each teacher to take a stack and grade every paper from start to finish. The other is to grade in a line: each teacher grades one question only, then passes the paper on. **For each way, what do the teachers need to exchange?**

![Two ways for four teachers to grade. On the left, a stack each, every paper graded from start to finish, with a dashed line joining the four stacks: they meet now and then to line up their standards. On the right, grading in a line: four desks for questions 1 to 4, papers passed along one by one, and the last desk still empty; a slow desk holds up the rest](assets/scene-exam-grading.en.svg)

With a stack each, every teacher has to know how to grade all four questions, and since each grades different papers, they meet now and then to line up their standards; otherwise the same answer could get different marks from different teachers. Grading in a line, each teacher needs to know only one question, but papers have to be passed along one by one, and if the desk ahead is slow, everyone after it waits.

Training on many GPUs works the same way. “Multiple GPUs” does not describe the training system. **It could mean complete replicas seeing different data, or each device holding only part of a model; both communicate, for different reasons.**

We will use a four-layer model. Sizes and costs below are teaching assumptions, not hardware benchmarks.

## Separate two needs first

<!-- path:step -->

If the full model fits on one device but training is slow, distributing data may help. If model state itself does not fit, it needs sharding or partitioned computation; replicating it does not solve OOM.

| Method | Main partition | Each device handles |
| --- | --- | --- |
| Data parallel / DDP | Data | Different examples through a complete model |
| FSDP / ZeRO | Some or all of the parameters, gradients, and optimizer state | Shards, with materialization when needed |
| Tensor parallel / TP | Within-layer matrices | Part of an operation |
| Pipeline parallel / PP | Layers | A stage and its microbatches |

These can be combined. Explain a configuration by drawing data flow, state placement, and communication timing rather than only naming “3D parallelism.”

> The grading analogy covers only what is split and what is passed. In DDP, what the replicas line up is not marks but gradients: each GPU computes the gradient for its own examples, the gradients are averaged, and every replica applies the same update, so the four copies stay identical. A pipeline passes intermediate results forward, and in the backward pass gradients travel all the way back. FSDP and tensor parallelism, also in the table, have no counterpart in grading.

## DDP computes local gradients, then synchronizes

<!-- path:step -->

How do replicas stay identical when each GPU sees different examples? First locate the point where their gradients meet:

```text
GPU 0: example A → all four layers → gradient g0 ┐
GPU 1: example B → all four layers → gradient g1 ├→ average → local updates
GPU 2: example C → all four layers → gradient g2 ┤
GPU 3: example D → all four layers → gradient g3 ┘
```

Each training process is identified by a rank. Replicas remain aligned when their initial parameters, optimizer state, and synchronized gradients agree. [PyTorch DDP](https://docs.pytorch.org/docs/stable/notes/ddp.html) synchronizes gradient buckets and can overlap communication with backward. The caller still arranges data partitioning.

DDP is a training interface; Ring AllReduce is one collective implementation algorithm. They are different layers of the system. DDP also works within one machine, and the backend and configuration determine communication algorithms. “DP means a parameter server; DDP means multi-node Ring” is not a definition.

Two examples per microbatch, four accumulation steps, and four data-parallel ranks give 32 examples per update. Do not multiply TP ranks into that sample count. Repetition or sampler padding can change the number of unique examples.

## The global denominator is easy to miss

<!-- path:step -->

Is averaging local mean losses always correct? Rank 0 has two valid tokens with summed loss four; rank 1 has six with summed loss six. Averaging their local means gives 1.5, while the token-weighted mean is 1.25. The first gives each rank half the weight; the second gives each valid token equal weight.

Let $T$ be valid tokens across the entire update window, $W$ the data-parallel world size, and $S_r$ rank $r$'s differentiable summed loss. If synchronization averages gradients, backpropagate locally through

$$
\widetilde{\mathcal L}_r=\frac{W S_r}{T}.
$$

After synchronization,

$$
\frac1W\sum_r\nabla\widetilde{\mathcal L}_r
=\frac{\sum_r\nabla S_r}{T}.
$$

Counts do not require gradients and must be aggregated first. If a framework sums gradients or adds other normalization, adjust the factor rather than applying it blindly.

```python
loss_sums = [4.0, 6.0]
valid_counts = [2, 6]
world_size = len(loss_sums)
global_tokens = sum(valid_counts)
local_objectives = [world_size * total / global_tokens for total in loss_sums]
ddp_average = sum(local_objectives) / world_size
assert ddp_average == 1.25
assert sum(total / count for total, count in zip(loss_sums, valid_counts)) / world_size == 1.5
```

This illustrates scalar accounting; the gradient result follows from the linear sum above. Accumulated microbatches need a denominator covering the entire window. A globally empty window must be skipped or rejected, not divided by zero.

## PS and ring: how do gradients reach the update?

<!-- path:step -->

In a Parameter Server (PS) design, workers send gradients to servers maintaining parameters or shards. It can be synchronous or asynchronous; PS does not itself mean stale gradients. A synchronous AllReduce instead returns the reduced result to every participant. Both need a definition of which samples belong to an update.

Ring AllReduce commonly combines reduce-scatter, which leaves each rank with a fully reduced shard, and all-gather, which distributes those shards. Separate a collective's semantics from its algorithm. [NCCL's introduction](https://developer.nvidia.com/blog/fast-multi-gpu-collectives-nccl/) explains ring communication; it is a historical article, not a claim that every current collective uses a ring.

<!-- path:result -->

Start with four ranks and 120 MB of gradients. Equal partitioning gives 30 MB chunks, sent over three rounds per phase. Across both phases, each rank sends 180 MB, rather than the 360 MB required to send its whole gradient separately to the other three ranks.

Generalize to $P$ ranks and a message of $S$ bytes per rank, assuming equal chunks on an ideal ring. Each round sends $S/P$, with $P-1$ rounds per phase. Thus **bytes sent per rank** are

$$V_{\text{send}}=2\frac{P-1}{P}S.$$

Received bytes are equal; counting both directions doubles this number.

With per-round latency $\alpha$ and effective bandwidth $B$, a simplified serial-round cost is

$$t_{\text{ring}}\approx2(P-1)\alpha+2\frac{P-1}{P}\frac{S}{B}.$$

This omits reduction computation, contention, chunk overlap, and actual topology. Large messages can be bandwidth-limited while small ones are latency-limited. The equation is not a substitute for profiling. How to estimate one all-reduce and measure communication waits with a profiler is covered in [Performance: multi-GPU communication and profiling](../12-infra/performance.en.md#communication).

```python
def ring_traffic(message_bytes, ranks):
    if type(ranks) is not int or ranks < 1 or type(message_bytes) is not int or message_bytes < 0:
        raise ValueError("expected positive integer ranks and nonnegative integer bytes")
    sent = 2 * (ranks - 1) * message_bytes / ranks
    return {"sent_per_rank": sent, "received_per_rank": sent, "rounds": 2 * (ranks - 1)}

assert ring_traffic(120_000_000, 4)["sent_per_rank"] == 180_000_000
assert ring_traffic(120_000_000, 1)["rounds"] == 0
```

### Asynchrony changes more than waiting time

Take $L(w)=w^2/2$ and learning rate 0.5. Starting at $w=2$, the first update gives 1. A current gradient of 1 then gives 0.5; a delayed worker's gradient computed at the old value 2 gives 0 instead. The stale update happens to be closer to the optimum here, but this is no general advantage: it follows a different optimization trajectory.

Record which parameter version each gradient was computed from, how stale an update may be, whether stale updates are dropped or reweighted, and how in-flight work is handled on recovery. Faster synchronization alone does not establish training equivalence.

## FSDP and ZeRO reduce replicated state

<!-- path:step -->

Which persistent allocations does sharding actually reduce? Suppose parameters, gradients, and optimizer states occupy 2, 2, and 12 GB. On four devices, ideal persistent state is:

| Strategy | Per-device state |
| --- | ---: |
| Replicate all | $2+2+12=16$ GB |
| ZeRO Stage 1: shard optimizer only | $2+2+12/4=7$ GB |
| ZeRO Stage 2: shard optimizer and gradients | $2+2/4+12/4=5.5$ GB |
| ZeRO Stage 3: shard all three | $(2+2+12)/4=4$ GB |

This excludes activations, communication buffers, and temporary gathers. Four GB is not a peak-memory promise, and the largest computational unit must still fit.

These stages correspond to [ZeRO](https://arxiv.org/abs/1910.02054)'s progressive sharding of optimizer states, gradients, and parameters. The [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) explains a full-sharding implementation. They are not identical APIs, but address duplicated training state.

How do shards participate in computation? One full-shard path that reshards after computation is:

```text
local parameter shard
    → all-gather parameters needed by the current module
    → forward / backward
    → reduce-scatter gradients
    → update the local shard with local optimizer state
```

Parameter release, backward regathers, and prefetching affect peak memory and communication. Dividing total training memory by device count is insufficient.

### Same communication volume, same speed? {#zero-communication}

Where do the updated parameters go? In Stage 2, each rank updates only its assigned parameter shard. Each still needs a complete model for the next forward, so the updated shards must be gathered. Avoiding persistent full gradients does not remove synchronization.

To calculate communication volume, use four ranks, 8 MiB each for the full gradient and parameter tensors, and evenly partitioned ring collectives. Count **payload sent per rank**, without adding received bytes again. A reduce-scatter or all-gather sends $8\times3/4=6$ MiB per rank:

| Simplified path for one update | Sent per rank |
| --- | ---: |
| DP: gradient reduce-scatter → gradient all-gather | 6 + 6 = 12 MiB |
| Stage 2: gradient reduce-scatter → local update → parameter all-gather | 6 + 6 = 12 MiB |
| Stage 3: gather for forward → release → regather for backward → gradient reduce-scatter | 6 + 6 + 6 = 18 MiB |

This instantiates the analysis in [ZeRO §7](https://arxiv.org/html/1910.02054v3#S7), assuming equal transfer precision for parameters and gradients, no gradient accumulation, and no extra regathers. Bucketing, parameter retention, and recomputation can change the path. The Stage 3 total is not universal.

The first two rows both send 12 MiB. At an assumed 3 MiB/ms, ignoring startup costs, each transfer takes 4 ms. Hide 3 ms behind independent computation and only 1 ms remains on the critical path. If the next operation needs all the data and there's no other work to do, the full 4 ms is exposed. These are two possible schedules, not timings assigned to DP and Stage 2.

Equal bytes still need not take equal time. Message sizes, launch timing, overlap with computation, and the slowest rank all affect waiting. Measure **volume, scheduling, and exposed wait**, not just whether the byte count increased. This is arithmetic, not a multi-GPU benchmark.

## TP splits individual matrix operations

<!-- path:step -->

Should two GPUs concatenate their partial outputs or add them? Start with a full matrix product: for $X=[1,2]$ and $W=\begin{bmatrix}1&3\\2&4\end{bmatrix}$, the output is $[5,11]$. Splitting the weight matrix by rows and the input along the matching dimension produces $[1,3]$ and $[4,8]$, which must be summed, not averaged. The combination rule depends on which dimension is partitioned.

Using row vectors, $Y=XW$ can be column-partitioned:

$$
\begin{aligned}
W&=[W_1\;W_2],\\
Y&=[XW_1\;XW_2].
\end{aligned}
$$

Partitioning the input dimension instead gives partial results to sum:

$$
\begin{aligned}
X&=[X_1\;X_2],\\
W&=\begin{bmatrix}W_1\\W_2\end{bmatrix},\\
Y&=X_1W_1+X_2W_2.
\end{aligned}
$$

[Megatron-LM](https://arxiv.org/abs/1909.08053) shows how complementary column and row partitions organize Transformer layers. Whether an intermediate remains sharded depends on the next operation; gathering after every layer may just move the data an extra time.

Frequent TP communication benefits from fast interconnects (for NVLink and NVSwitch, see [GPU architecture](../12-infra/gpu-architecture.en.md)). Splitting small matrices too finely can cost more in communication and scheduling than it saves.

For the full calculation, read [Tensor parallelism: two GPUs, one layer](tensor-parallel.en.md). A two-layer FFN follows forward and backward, separates concatenation from summation and averaging, and explains the conditions behind “four collectives per Decoder layer.”

## PP divides layers and schedules microbatches

<!-- path:step -->

Place layers 1–2 on GPU 0 and 3–4 on GPU 1. With one serial batch, the second device starts idle and the first later waits. Microbatches let stages process different data concurrently.

For an ideal equal-time, zero-communication GPipe-style fill/drain schedule, with $P$ stages and $M$ microbatches, utilization is approximately

$$
\frac{M}{M+P-1}.
$$

<!-- path:result -->

Two stages and four microbatches give 80%.

Real bubbles, forward/backward imbalance, uneven layers, and memory limits alter this estimate. More microbatches are not free. [GPipe](https://arxiv.org/abs/1811.06965) is a primary reference for the mechanism.

**Operation order and weight-update timing are separate choices.** 1F1B alternates forward and backward operations in steady state; it does not require an optimizer update after each microbatch. Synchronous training can accumulate the full batch first. [PyTorch pipelining](https://docs.pytorch.org/docs/2.14/distributed.pipelining.html) supports multiple schedules. Discuss [PipeDream](https://arxiv.org/abs/1806.03377)'s asynchronous updates and weight stashing separately, with explicit weight versions.

### Why does PipeDream retain old weights?

For a two-layer scalar model $y=bax$ with $x=1,a=2,b=3,L=y^2/2$, forward gives 6 and the correct $\partial L/\partial a$ is $6\times3=18$. Reusing the old activation but a newly updated $b=4$ gives 24. This illustrates the version issue, not a complete PipeDream schedule.

When a pipeline allows updates between a microbatch's forward and backward passes, parameters can change in between. Weight stashing retains the forward version so backward uses matching local derivatives. [PipeDream](https://arxiv.org/abs/1806.03377)

Retained versions consume state. Local forward/backward consistency does not automatically mean every stage uses the same global version, or make asynchronous training equivalent to synchronous large-batch SGD. Compare update semantics as well as throughput, not just pipeline bubbles.

## SP, CP, and EP partition different things

<!-- path:optional -->

Start with a concrete question: split eight tokens across two GPUs, four each—can each GPU work independently? If each device computes causal attention only locally, token eight loses access to the first four tokens. That changes the model. CP must preserve those dependencies while distributing memory and computation; concatenating local outputs is insufficient.

| Method | What to inspect | What cannot be omitted |
| --- | --- | --- |
| Sequence parallel / SP | In Megatron, sequence-sharded activations around operations such as LayerNorm and dropout, alongside TP | This does not mean attention is split along the sequence across devices (the accompanying TP splits heads) |
| Context parallel / CP | Inputs and activations split along the sequence; each device holds one stretch of context | Local queries still need remote keys and values, so an exchange must be arranged |
| Expert parallel / EP | Expert placement across devices | Token dispatch, result combination, and load imbalance |

These names follow [Megatron's SP / CP distinction](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html). Other frameworks may use SP more broadly. Inspect the data flow, not only the name.

EP solves a different problem. If a token selects two remote experts, send its activation, then return and combine the weighted results at the original position. [Megatron's MoE parallelism guide](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md) describes composition with other strategies. The fraction of selected experts is not a communication-byte ratio or a guaranteed speedup. Hot experts can still leave other devices waiting.

<span id="serving-dp-does-not-always-mean-independent-replicas"></span><span id="where-does-pp-keep-kv-and-what-crosses-a-boundary"></span>

## How are GPUs split when serving? {#eight-gpus}

<!-- path:optional -->

The parallelism used in training needs a different question at serving time: with the same eight GPUs, do all eight cooperate on one model (TP8), or do eight replicas take requests separately (DP8)? How are MoE experts spread across replicas? Which GPU holds PP's KV, and how many bytes cross a stage boundary each step? Those calculations live in [vLLM and SGLang: several ways to use several GPUs](inference-frameworks.en.md#deployment-map), next to the engine's scheduling.

## Offload moves state, but transfers still take time

<!-- path:optional -->

For example, transfer 2 GB of gradients out and 2 GB of weights back in sequence, with assumed effective bandwidth of 25 GB/s in each direction. Transfer alone takes `2/25 + 2/25 = 0.16` seconds, before the CPU update. These are decimal GB and hypothetical values, not a measured device specification.

That is why offload needs both a capacity budget and a time budget. CPU memory relieves GPU pressure; it is not free expansion. CPU optimizer updates require accounting for outgoing gradients, returning parameters, and CPU compute. With small batches, a fast GPU can spend its time waiting for the CPU. [ZeRO-Offload](https://arxiv.org/abs/2101.06840) studies these placement and scheduling choices.

Dividing ideal state memory by device count covers only part of the budget. Temporary materialization, activations, prefetching, bandwidth, and optimizer completion still matter. Larger models, longer sequences, and more devices can each move the bottleneck.

Hiding this time requires independent computation and timely arrival of weights needed by the next step. The critical path depends on dependencies, prefetch granularity, memory, and contention; taking one `max` over every duration is not a complete schedule model.

## Recovery needs more than parameters

<!-- path:optional -->

The simplest verifiable checkpoint boundary drains the pipeline after a synchronous update. Decide which states to restore or explicitly reset:

| State | What can change if omitted |
| --- | --- |
| Parameters, optimizer, scheduler, step | Adam momentum or the learning-rate trajectory |
| RNG, sampler / data cursor | Repeated or skipped samples and changed augmentations |
| Partial gradient accumulation and valid-token counts | A different batch or denominator |
| Shard mapping, parameter versions, in-flight microbatches | Mismatched state or repeated application of old gradients |

Not every system supports recovery at arbitrary instants. Compare one more step after saving with one more step after reloading, fixing randomness and checking loss, gradients, and updated parameters. If changing world size is supported, test resharding separately. Successfully opening a checkpoint file is not a correctness test.

## Check correctness before chasing throughput

<!-- path:step -->

Use a tiny model, fixed samples, and disabled dropout to compare one single-device and distributed update: loss, valid-token count, gradients, and updated weights. Then test variable lengths, empty samples, accumulation, and checkpoint restoration.

For performance, record valid tokens/s, per-device peaks, communication, and straggler waits. High utilization alone does not establish useful work; padding and repeated failed attempts are not productive throughput.

Start simply: a DDP baseline if the model fits; sharding when state does not fit; TP for oversized within-layer computation; PP for layer partitioning. Every added parallelism should explain both the saving and the new communication.

For a code walkthrough of these three basic partitions, read `data_parallelism_main`, `tensor_parallelism_main`, and `pipeline_parallelism_main` in [Stanford CS336's `lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_07.py). Trace data slices, gradient reductions, and stage-to-stage transfers. The latter two demonstrate forward passes only, leave backward as an exercise, and omit communication/computation overlap. Use them to understand data flow, not as complete production trainers. When extending them into a multi-step training exercise, also check where gradients are cleared so they do not accumulate across updates unintentionally.
