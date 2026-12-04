# 推理与部署

**中文** · [English](inference.en.md)

**第一次读，先看这三篇：**

1. [下一个 token 怎么选？](../00-foundations/core/decoding.md) 模型给出一排分数。换个温度，为什么同一句话可能接出不同的词？
2. [上一步算过的东西，哪些能留？](../00-foundations/deep-dives/kv-cache-and-inference.md) 把已经算好的键和值（KV cache）留给下一步，不等于把答案也存好了。
3. [一个请求，从输入到最后一个 token](../06-systems/runtime-reading/prefill-decode.md#token-trace)。跟着四个输入、三个输出走一遍，看清预填充（prefill）算出了什么，解码（decode）还要算什么。

已经懂了单条请求，想看多人同时用会怎样？看[长提示词怎样跟正在输出的请求分一轮算力](../06-systems/llm-serving.md#token-budget)。要估算能接多少请求，再读[服务容量](../06-systems/serving-capacity.md)。

<!-- widget:topic-index -->
