# Inference and serving

[中文](inference.md) · **English**

**New to inference? Start with these three notes.**

1. [How is the next token picked?](../00-foundations/core/decoding.en.md) The model returns a score for each token. Why might the same prompt end differently if you change the temperature?
2. [What can the model keep from the last step?](../00-foundations/deep-dives/kv-cache-and-inference.en.md) The KV cache holds keys and values, not ready-made answers.
3. [Follow one request from prompt to final token.](../06-systems/runtime-reading/prefill-decode.en.md#token-trace) With four inputs and three outputs, you can trace exactly where prefill ends and what decode still has to compute.

To see what changes when requests share a GPU, follow [a long prompt arriving mid-stream](../06-systems/llm-serving.en.md#token-budget). For the separate question of how many requests fit, see [serving capacity](../06-systems/serving-capacity.en.md).

<!-- widget:topic-index -->
