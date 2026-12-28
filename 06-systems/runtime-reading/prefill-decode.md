# 一次生成：从 prefill、decode 到引擎调度

**中文** · [English](prefill-decode.en.md)

小辰光（小时候）过生日，在家里玩寻宝。等前面的小朋友找好，轮到你，已经过了 40 秒。第一张卡片钉在墙上，四行字一起摆在眼前，看完、想明白第一件宝藏在哪，用了 60 秒。第一件底下压着一张纸条，写着第二件藏在哪；第二件里又夹着下一张。后面每读一张纸条、知道下一件在哪，要 20 秒。**卡片上的四行字可以一起看，后面的宝藏为啥只能一件一件找？**

![寻宝：墙上钉着第一张卡片，四行字；虚线从卡片指到花盆（1），花盆底下压着纸条；再指到书架（2），书里夹着纸条；最后指到礼物盒（3），是大奖。下面一条时间条按比例分成四段：等 40 秒、看卡片 60 秒、20 秒、20 秒；1、2、3 分别在 100、120、140 秒](../assets/scene-treasure-hunt.svg)

四行字本来就写在卡片上，一眼能全看到。第二件藏在哪，要找到第一件才知道；第三件又要等第二件。所以第一件要到 40 + 60 = 100 秒才知道在哪，后面两件各隔 20 秒，到 140 秒三件都有了着落。第三件就是大奖，底下没有纸条，不用再读。

一次生成也是这样。输入很长，模型却能一起处理；回答明明很短，为什么还要一个 token 接一个 token 地生成？区别在于：输入已经给定，后面的输出还得等前面的结果。处理已知输入叫预填充（prefill），随后逐步生成叫解码（decode）。先跟一条很短的请求走一遍，就容易看清这两个阶段怎样配合缓存工作。

下面先看普通的因果 Transformer：不启用推测解码，不提前结束，权重固定，省略多模态编码。弄清这条路径，再到 vLLM 和 SGLang 的源码里找相应状态。

## 四个输入、三个输出，究竟算了几次？ {#token-trace}

<!-- path:step -->

输入提示（prompt）有四个 token：`A B C D`，模型接着生成 `E F G`。假设缓存起初是空的，提示词一次算完。每走一行，留意两件事：哪些位置已经算过？哪个 token 刚选出来、还没送回模型？

| 阶段 | 本轮输入 | 累计缓存 | 新输出 |
| --- | --- | --- | --- |
| 预填充 | A B C D | A B C D 的 KV | E |
| 第一次 decode | E | A B C D E 的 KV | F |
| 第二次 decode | F | A B C D E F 的 KV | G |

“新输出”这一列，每次都由本轮最后一个位置的 logits 采样得到。Logits 是模型给词表中各个 token 的未归一化分数。这里 KV 指各层注意力保存的键（key）和值（value）；表里只写它们对应哪些 token，不展开每层的张量。

得到 G 后如果请求结束，就不必再为 G 执行一次前向。**采样出 E，与计算 E 的 KV，是两个时刻。** 模型先根据 D 位置的输出选出 E；下一次把 E 输入模型，才会算出 E 自己的 KV。

所以这个例子是一次 prefill 加两次 decode，不是“生成三个 token 就必定做三次 decode”。这里数的是模型前向次数，不是 GPU 核函数（kernel）的执行次数：一次前向包含很多算子，prefill 本身也可能分块执行。

把时间也放进来会更直观。假设排队 40 ms，prefill 用 60 ms，后面两次 decode 各用 20 ms；为方便手算，忽略分词、传输和其他开销：

| 从提交请求开始 | 刚完成的事 | 用户能看到什么 |
| --- | --- | --- |
| 40 ms | 排队结束，开始计算 | 还没有输出 |
| 100 ms | Prefill 完成，采样 E | 第一个 token |
| 120 ms | 输入 E，采样 F | 第二个 token |
| 140 ms | 输入 F，采样 G，请求结束 | 第三个 token |

<!-- path:result -->

这时首 token 延迟（TTFT）是 100 ms，后续两次输出间隔都是 20 ms，整条请求耗时 140 ms。

> 寻宝的类比只管先后：已经写好的可以一起看，要靠上一步结果的只能一步一步来。模型每走一步，读的不只是上一张纸条，还有缓存里前面所有位置的 KV；下一个 token 也不是纸条上写死的，而是按概率采样出来的。

减少排队能让用户更早看到 E，却不一定缩短 F 和 G 之间的等待。这些是假设时间，用来区分指标，不代表任何引擎的速度。

增大 batch 可能提高吞吐量，却让用户更晚看到首个 token。假设等下一批多花了 30 ms，合批后 prefill 只省下 10 ms，那么首 token 延迟（TTFT）就从 100 ms 变成了 120 ms。后续 token 的输出间隔（ITL）要另外测。

算吞吐量时，先说清楚数的是什么。假设服务在同一个 10 秒窗口内完成了 20 条请求，输出了 600 个 token。那么请求吞吐量是 2 条/秒，输出吞吐量是 60 token/秒。后者是所有请求加起来的速度，不能用它倒推出单个用户的等待时间。

如果两条请求共享前缀 A B C，只有最后一个 token 不同呢？[前缀缓存（prefix cache）](../inference-frameworks.md#prefix)命中前三个位置时，第二条请求只用对最后一个输入做 prefill。这样可能缩短 TTFT，但生成每个新 token 时仍要读前面的 KV，输出间隔未必跟着变短。

```mermaid
flowchart TD
    P[已知输入 A B C D] --> F[Prefill：处理四个位置]
    F --> K[缓存 A B C D 的 KV]
    F --> E[采样得到 E]
    K --> D[Decode：输入 E 并读取历史 KV]
    E --> D
    D --> U[缓存增加 E 的 KV]
    D --> O[采样得到 F，继续或结束]
```

**输出三个词，为什么只多存了两个位置？** 回到报名助手。输入是六格，回答是「周四 / 18 / 点」。从空缓存开始，预填充（prefill）读完六格就能选出「周四」。接下来读回「周四」得到「18」，再读回「18」得到「点」。

<!-- widget:event-case -->

如果答满三个词就停，用户看到三个词，KV 缓存（KV cache）里却只有 $6+2=8$ 个位置。若要让模型自己再选出结束符（EOS），就得读回「点」，这才有第 9 个位置。

<!-- path:result -->

可以再数一次这个头里有多少对查询和键真正互相可见。预填充时，第一个位置能看自己，第二个能看两个，依此类推，一共 $1+\cdots+6=21$ 对。有缓存的两次解码（decode）各算一行，合计 **21 + 7 + 8 = 36** 对。每次都重算整个前缀，就要算三次三角形，合计 **21 + 28 + 36 = 85** 对。

这两个数只数因果掩码允许的注意力位置对，不是 GPU 指令数，更不能说有缓存就快了 $85/36$ 倍。

## Prefill 能并行，为什么不算偷看答案？ {#causality}

<!-- path:step -->

输入四个 token 已经全部给定，每层可以一起计算它们的投影，再用因果掩码（causal mask）限制注意力范围：A 不能看 B，B 不能看 C。并行的是这些已知位置的计算，不是允许每个位置使用未来信息。

拿同一个注意力头数一遍。预填充时有 4 个查询（query）和 4 个键，但不是 16 个位置对都能用：A 只看 A，B 看 A、B，依此类推，下三角一共 $1+2+3+4=10$ 对。等 E 送回模型，只有 E 发起新查询，它能看 A 到 E，共 5 对。

如果此时关掉 KV cache，重新输入 A 到 E，完整前向里会有 $1+2+3+4+5=15$ 个有效位置对。**最后一行仍然是那 5 对**；缓存省去的是前四行的重算，不是让 E 少看四个位置。这里数的是因果掩码允许的位置对，不是 GPU 实际执行的指令数，不能说解码就快了三倍。把最后一行写成公式，就是：

$$
o_t=\operatorname{softmax}\!\left(\frac{q_tK_{\leq t}^{\mathsf T}}{\sqrt{d}}\right)V_{\leq t}.
$$

历史 KV 不用反复做投影，但新的查询仍然要与它能看到的历史键计算注意力，再对相应的值加权求和。KV 缓存**省掉了重复投影，却没有省掉读取长上下文的开销**。滑动窗口、稀疏注意力或压缩状态会改变这里的访问范围，要另外分析。

训练时，数据中的回答通常也是已知的，所以可以在因果掩码下同时预测多个回答位置。计算损失时，要把预测与下一个 token 对齐（label shift），并通过损失掩码（loss mask）选出参与训练的位置。这里算的是给定前缀后的概率，不是在一次前向里自由生成完整回答。更详细的缓存推导见 [KV cache](../../00-foundations/deep-dives/kv-cache-and-inference.md)。

## 同一组 GPU，为什么两个阶段的瓶颈不同？ {#cost}

<!-- path:step -->

Prefill 同时处理多个位置，线性层通常能组成更大的矩阵乘法；小批量 decode 中，每条请求只推进少数 token，却可能需要读取大量权重和历史 KV。因此前者往往更容易用满算力，后者常受显存带宽或小算子启动开销限制。

这是排查时的初步判断，不是定律。长上下文注意力、多卡通信、MoE 路由、更大的解码批次和 CPU 调度都可能改变瓶颈。可以先估算：光是计算或搬运这些数据，至少需要多久？再用性能分析工具（profiler）验证：

$$
T_{\mathrm{step}}\gtrsim\max\!\left(\frac{F}{P_{\mathrm{eff}}},\frac{M}{B_{\mathrm{eff}}}\right).
$$

这里 F 是运算量，M 是需搬运的字节，另外两项是有效算力和有效带宽。真实时间还包含通信、启动、依赖与排队，不能直接代入硬件宣传的峰值就当实测。

两个阶段各落在 roofline 的哪一侧，可以按算术强度算：prefill 一次处理几百上千个位置，线性层每读 1 字节权重要做几百次运算；小批量的 decode 每读 1 字节只做一两次。具体数字见 [decode 的 roofline 算例](../../12-infra/performance.md#decode-batching)；这两段时间怎样决定一张卡能接多少请求，见[容量](../serving-capacity.md)。

举个只算 KV 容量的例子：32 层、8 个 KV 头、每个头的维度为 128、每个元素 2 字节。一个 token 在所有层的 KV 共占：

$$
2\times32\times8\times128\times2=131072\ \text{bytes}=128\ \text{KiB}.
$$

缓存 4096 个 token 就是 512 MiB；16 条请求都缓存这么长，合计 8 GiB。这里没有计入权重、缓存块内未用满的空间和计算临时空间，也未考虑跨请求共享或跨卡分片；算出的是整个模型所需的逻辑 KV 容量，不一定等于单卡分配量。实际容量还要看层类型与实现。改变 KV 头的数量会改变缓存量，说明 **GQA 这样的架构选择会直接影响系统并发能力**。

### 训练的一步更像 prefill {#training-side}

训练时整条序列都已知，一步前向就像对整个 batch 做一次 prefill：所有位置一起进矩阵乘法，不需要 KV cache，也没有逐 token 的 decode 循环。反向传播再做约两倍于前向的运算，前向加反向合计约为每个参数、每个 token 6 次运算，见[预训练流程](../../00-foundations/deep-dives/pretraining-pipeline.md)。每张卡一次也要处理成千上万个 token，矩阵乘的算术强度远在屋脊点右边，所以训练主要看算力用到了几成，也就是 [MFU](../../12-infra/performance.md#mfu)；逐元素运算和多卡通信仍会拖慢它，MFU 往往只有三到五成。训练的显存花在激活、梯度和优化器状态上，而不是 KV cache，见[精度与显存](../../00-foundations/deep-dives/precision-and-memory.md)。

RL 训练是个例外：rollout 要先生成回答，走的还是 decode。所以 RL 系统常把生成交给推理引擎，训练端只做前向和反向，见 [RL 系统](../rl-systems.md)。

## 长输入和正在生成的回答，怎样一起调度？ {#scheduling}

<!-- path:step -->

假设本轮预算是 8 个待计算 token：请求 A 刚来，有 12 个 prompt token；B 已经在生成，只需推进 1 个 token。一种合法安排是给 B 1 个位置，给 A 的 prefill 7 个位置。下一轮 A 还剩 5 个 prompt 位置，B 则可以继续生成。

注意，A 算完前 7 个输入位置，还不能开始回答：它的完整问题尚未读完。这一轮留下的是中间 KV，下一轮从剩余输入继续。B 的前缀已经齐了，所以同一轮就能采样新的输出。**放进同一批处理，不代表两条请求都在做同一种工作。**

这只是教学调度，不是某框架保证采用的策略。它说明三个限制要一起满足：

- **计算预算**：一轮能处理多少新位置，而不只是能塞多少条请求。
- **缓存预算**：这些位置需要写到哪里；没有空间时，继续接请求可能需要抢占或等待。
- **延迟目标**：整块处理长输入，可能让正在输出的用户等太久；切得太碎又会增加调度和执行开销。

连续批处理允许已结束请求离开、新请求加入；分块预填充则允许长输入分几轮完成。二者相关但不是一个开关。P–D 分离又是另一件事：prefill 和 decode 放到不同资源池，还要支付 KV 转移和两个队列的成本，见[推理部署方式](../inference-frameworks.md#deployment-map)。

## 回到 vLLM 与 SGLang 的源码 {#source-paths}

<!-- path:optional -->

以下链接固定到 2026-10-30 的快照。表里只跟普通生成路径，VLM、推测解码和专门硬件后端有额外分支。

| 想追的动作 | vLLM | SGLang |
| --- | --- | --- |
| 收集状态并推进一轮 | [EngineCore.step](https://github.com/vllm-project/vllm/blob/913fccd11847f5b4d4769e3a69c8925f955bc29e/vllm/v1/engine/core.py#L674) | [event_loop_normal](https://github.com/sgl-project/sglang/blob/dde1ef21a03da18fe226308fb27043013297e38e/python/sglang/srt/managers/scheduler.py#L2049)；另有 overlap 路径 |
| 给请求分配本轮工作 | [Scheduler.schedule](https://github.com/vllm-project/vllm/blob/913fccd11847f5b4d4769e3a69c8925f955bc29e/vllm/v1/core/sched/scheduler.py#L698) | [get_next_batch_to_run](https://github.com/sgl-project/sglang/blob/dde1ef21a03da18fe226308fb27043013297e38e/python/sglang/srt/managers/scheduler.py#L4014) |
| 把计划变成模型执行 | [V2 execute_model](https://github.com/vllm-project/vllm/blob/913fccd11847f5b4d4769e3a69c8925f955bc29e/vllm/v1/worker/gpu/model_runner.py#L1790) | [worker 将 ScheduleBatch 转为 ForwardBatch](https://github.com/sgl-project/sglang/blob/dde1ef21a03da18fe226308fb27043013297e38e/python/sglang/srt/managers/tp_worker.py#L626) |
| 查找可复用前缀 | [KVCacheManager.get_computed_blocks](https://github.com/vllm-project/vllm/blob/913fccd11847f5b4d4769e3a69c8925f955bc29e/vllm/v1/core/kv_cache_manager.py#L266) | [RadixCache.match_prefix](https://github.com/sgl-project/sglang/blob/dde1ef21a03da18fe226308fb27043013297e38e/python/sglang/srt/mem_cache/radix_cache.py#L369) |

vLLM 的 scheduler 用“已计算多少 token、还有多少需要推进”统一安排工作，并不要求把 prefill 和 decode 写成两个完全独立的调度循环。EngineCore 把计划交给 executor，runner 再处理设备侧状态；不要把计划结构误读成已经拼好的全部 GPU 输入。

SGLang 的普通循环先接收请求，再选 batch、执行和处理结果。`ScheduleBatch` 有 extend/decode 准备路径；worker 再构造 `ForwardBatch`，调用 model runner。Overlap 模式会调整 CPU/GPU 工作的重叠，不能把普通循环的顺序图直接当所有配置的逐时执行图。

缓存也有细节：这个 vLLM 快照的命中检查会为取得下一 token 的 logits 留出重算末位置的需要，块对齐还可能扩大重算范围。SGLang 的 radix 查找除了 token 序列，还考虑 `extra_key` 命名空间。**文本相同，不足以证明缓存可复用**；也不要把 radix 树理解成唯一的缓存后端。早期设计分别可看 [PagedAttention](https://arxiv.org/abs/2309.06180) 与 [SGLang 论文](https://arxiv.org/abs/2312.07104)，当前执行行为以固定源码为准。

## 哪些优化会进一步影响学习？ {#learning}

<!-- path:optional -->

在线服务更关注回答质量、首 token 延迟和输出间隔；RL 的生成端还要留下足够的记录，让训练端知道每条回答是怎样采样出来的。

| 改动 | 服务侧首先看到 | 训练侧还要检查 |
| --- | --- | --- |
| 增大 batch | 吞吐可能提升，也可能多排队 | rollout 版本会不会更旧；是否只消费了更快完成的样本 |
| 减小输出上限 | 单请求更快结束 | 截断率、长度分布、奖励是否被改变 |
| 调整温度 / top-p | 输出多样性与成功率变化 | 记录的是哪个采样分布的对数概率（logprob），目标是否与之匹配 |
| 刷新生成权重 | 新模型开始提供回答 | 旧 KV 是否失效；在途请求和版本如何处理 |

不能因为只改了调度或缓存，就认定算法结果一定不变。即使数学上的计算相同，浮点运算的顺序也可能影响接近决策边界的采样。先比较固定输入的 logits 或对数概率，再比较生成统计和下游评估，比要求每条随机回答逐字相同更有用。

例如把输出上限从 256 降到 64，平均完成时间可能更短。但原本需要第 65 个 token 才给出答案的样本，现在会被截断。如果它们随后被当作低分 rollout 训练，模型收到的反馈已经变了。讨论这次改动时，需要把“少生成了多少内容”和“同样的内容生成得快了多少”分开。

## 自己验证一次 {#exercise}

<!-- path:optional -->

运行[小实验](code/runtime_checks.py)，它会比较完整因果 attention 和逐 token KV 计算；再故意允许看未来，结果就不再一致。它还会检查同一批位置的分块计算，以及 KV 容量手算。

回到真实引擎，先固定权重、tokenizer、输入 token、位置、精度和采样参数。记录冷/热缓存、排队时间、首 token 延迟、输出间隔和完整请求耗时。等量的请求数不代表等量的 token 工作；比较两种调度时，要保留相同的输入输出长度分布。

想看这条生成路径怎样接到 RL 训练，读[沿 NeMo RL 读一次更新](nemo-rl.md)。
