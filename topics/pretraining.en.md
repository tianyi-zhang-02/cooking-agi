# Pretraining and scaling

[中文](pretraining.md) · **English**

**Follow two weather reports through one training update.**

1. [Which position predicts the next word?](../00-foundations/deep-dives/language-model-objective.en.md) After `rain`, the target is `stops`, not another copy of `rain`. Training has the rest of the report to check against; generation doesn't.
2. [How many predictions fit in a pack?](../00-foundations/deep-dives/pretraining-pipeline.en.md#weather-pack) The same ten tokens give nine targets as a continuous stream, but only eight if the reports are independent. Which prediction disappears?
3. [How can one batch have two mean losses?](../learn/pretraining/README.en.md#weather-update) The short report contributes two targets and the long one six. The mean is 1.25 per token, but 1.5 if each report gets an equal vote.

Writing your own loop? Follow the gradients through [one parameter update](../00-foundations/deep-dives/training-step.en.md#token-mean). If you're choosing between more parameters and more training data, go straight to [the compute budget](../00-foundations/scaling/compute-optimal.en.md).

<!-- widget:topic-index -->
