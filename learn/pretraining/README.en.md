# Pretraining: from data to a reliable update

[中文](README.md) · **English**

The two weather reports are packed without letting one predict the start of the other. That leaves eight targets. If we process each report separately to save memory, should each backward pass count for half an update? Not if we want each **token** to count equally.

## First, understand one small step on one device

<span id="weather-update"></span>

Take `rain stops EOS` and `wind from the west at noon EOS`. In each report the first word supplies context and EOS is the last target. Suppose the **summed** losses are 4 on the short report's two targets and 6 on the long report's six. Those are example losses, not values we can infer from the text.

The token-weighted mean is $(4+6)/(2+6)=1.25$. Averaging the two sequence means instead gives $(2+1)/2=1.5$. The data did not change, but each token's weight in the objective did. Gradient accumulation, distributed training, and padding all bring this small issue back.

Imagine putting one report in each microbatch. If the backward pass uses each report's **mean** loss, weight those means by 2/8 and 6/8 before accumulating the gradients. If it uses **sums**, divide both by the same total of eight targets. Either way, take one optimizer step after both backward passes. Equal weights of 1/2 would instead train for the average report. [One training step](../../00-foundations/deep-dives/training-step.en.md#token-mean) shows where backward ends and the optimizer step begins.

Need to retrace a step? [Next-token prediction](../../00-foundations/deep-dives/language-model-objective.en.md) shows where the labels come from; [the packing example](../../00-foundations/deep-dives/pretraining-pipeline.en.md#weather-pack) shows why we counted eight rather than nine. To write your first loop, start with the [two-example PyTorch update](../../00-foundations/pytorch/README.en.md).

For a different objective, [multi-token prediction](../../00-foundations/deep-dives/multi-token-prediction.en.md) adds targets farther ahead. Check which heads would look past the end of a report and whether the inputs reveal their targets. For unstable gradients or poor validation results, see [initialization](../../00-foundations/deep-dives/activation-and-initialization.en.md), [optimizers](../../00-foundations/deep-dives/optimizers.en.md), or [training diagnosis](../../00-foundations/deep-dives/generalization.en.md).

## Then consider precision, memory, and multiple devices

These interventions act at different levels. BF16 changes number representation; recomputation changes stored intermediates; FSDP changes where state lives; TP partitions a matrix computation. All can affect memory, but they are not interchangeable switches.

<details markdown="1">
<summary>Troubleshooting: NaNs, memory and multi-GPU runs</summary>

| Symptom | Check first | Continue with |
| --- | --- | --- |
| Inf / NaN loss | Numeric range, scaling, and clipping order | [Precision and memory](../../00-foundations/deep-dives/precision-and-memory.en.md) |
| Weights fit but backward runs out of memory | Activations, optimizer state, temporary tensors, sequence length | [Precision and memory](../../00-foundations/deep-dives/precision-and-memory.en.md) |
| Results change with device count | Data partitioning, valid-token counts, synchronization, randomness | [Distributed training](../../06-systems/distributed-training.en.md) |
| High utilization but poor throughput | Useful-token throughput, recomputation, communication, waiting | [Distributed training](../../06-systems/distributed-training.en.md) · [How MFU is computed](../../12-infra/performance.en.md#mfu) |

</details>

On a first pass, the overview's distinction between DDP, FSDP, TP, and PP is enough. For the mechanics inside a layer, continue with [two GPUs computing one FFN](../../06-systems/tensor-parallel.en.md): follow the calculation from `[2, −1]` to `[9, 6]`, then trace the input gradient to see where communication happens. Framework configuration names can wait.

Once data and model parallelism are clear, read [DDP, FSDP2, and training stacks](../../06-systems/training-frameworks.en.md). Follow parameter gathering and gradient updates to see what sharding saves and why it can take more time. The note also explains the responsibilities of Trainer, Accelerate, NeMo RL, and generation engines.

## Chapter contents

<!-- widget:study-atlas -->

## Put it to use

Run forward, backward, and one update on a fixed tiny batch and save the parameter changes. Change only one condition, such as accumulation steps or precision. Compare outputs, gradients, and the update within appropriate tolerances before scaling up.

Worked numbers test mechanisms; they are not hardware benchmarks. Report model version, sequence length, effective batch, dtype, hardware, and timing boundaries for actual memory or speed measurements.

Continue with [SFT and post-training](../../05-post-training/README.en.md), or turn to [generation and inference](../inference/README.en.md).
