# 选 benchmark 之前，先把要比较的事写清楚

**中文** · [English](benchmark-protocols.en.md)

帮爸妈挑新手机。两台价钱差不多，A 的跑分高出一大截。可爸妈平时用得最多的，是拍照、跟家里视频，出门一整天最好不用充电。**跑分高的那台，就是该买的吗？**

![左边是两台手机 A 和 B，下面的跑分条 A 比 B 长一截；右边列着爸妈用得最多的三件事：拍照、跟家里视频、出门一天不充电，每一件旁边都标着“跑分没测”](assets/scene-phone-score.svg)

如果这个分数测的是处理器速度，它就回答不了「视频通话一小时，哪台更费电」。换个测法：让两台手机在相同亮度和网络条件下通话一小时，再看各掉了多少电。比拍照，就对着同一处夜景拍。

想挑一个能读长报告的助手，也得先说清楚拿它来做什么。是找到原文里的一行字，还是发现附录已经更正了那一行？后者还要结合两处证据。知识问答总分再高，也看不出它会不会引用出处、证据不够时会不会拒答。

这篇不列“最新最强”的排行榜。它给一套可复用的测试方法：先选问题，再定协议，然后解释分数。核对日期：2026-10-16；旧 benchmark 可用于历史可比性，但不能因此叫它当前最有区分度的测试。

> 把两台手机的亮度调成一样，换到评测里，就要问两边用的提示模板和答题条件是否可比。还得另查一件事：测试题有没有进过训练集？见过原题和会解新题，跑出来可能是同一个分数。

## 每种测试回答什么问题？ {#1}

<!-- path:step -->

比如，报告里有一张发车时刻表，附录又更正了时间。「时刻表上写的是几点？」考的是定位；「乘客应该几点去，为什么？」得把两处证据连起来。同一份报告就能出两种题。先选你真正在意的那一种，再让两个模型在相同条件下回答。

<details markdown="1">
<summary>需要选具体基准时，再展开这张对照表</summary>

| 想知道什么 | 可以参考的测试 | 还需要补什么 |
| --- | --- | --- |
| 学科知识与选择题能力 | [MMLU](https://github.com/hendrycks/test)；前沿模型已超过 90%（例如 2025-01 [DeepSeek-R1 报告](https://arxiv.org/abs/2501.12948)的表 4：OpenAI-o1-1217 为 91.8%，DeepSeek-R1 为 90.8%），拉不开差距时改看 [MMLU-Pro](https://arxiv.org/abs/2406.01574)、[GPQA](https://arxiv.org/abs/2311.12022) 或 [HLE](https://arxiv.org/abs/2501.14249) | 开放式回答、引用、真实任务与数据污染检查 |
| 中文学科知识 | [C-Eval](https://github.com/hkust-nlp/ceval) | 中文交流、行业语言、混合语言和领域任务 |
| 代码能否通过测试 | [LiveCodeBench](https://livecodebench.github.io/)；按发布版本取题，截至 2026-10 [最新的 `release_v6`](https://github.com/LiveCodeBench/LiveCodeBench) 收的是 2023-05 到 2025-04 的 1,055 道题；题目早于模型的训练截止日期，就不能仅凭时间保证模型没见过，但也不能据此认定它进入了训练集 | 依赖环境、安全与维护性 |
| 仓库级代码修改 | [SWE-bench Pro](https://arxiv.org/abs/2509.16941)；OpenAI 2026-02 起[不再报告 SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)，理由是接近做满、测试有错和题目泄漏 | 评分测试本身是否可靠、运行环境、代码审查 |
| 长上下文中的查找、关联、汇总 | [RULER](https://arxiv.org/abs/2404.06654) | 自然文档的歧义与真实工作流程 |
| 更复杂的真实长文任务 | [LongBench v2](https://arxiv.org/abs/2412.15204) | 你的文件分布、成本与用户要求 |
| 对话是否有用 | 人审或校准后的 judge | 格式偏好、事实、执行结果要分开 |

</details>

选择题正确率不能直接代表聊天好用；代码通过测试也不保证没有安全问题。HELM 的重要思路是把[场景与多个评价维度](https://arxiv.org/abs/2211.09110)一起看，而不是找一个数字替全部行为排名。

## 同名 benchmark，也可能不是同一场考试 {#2-benchmark}

<!-- path:step -->

最少保存下面这份实验清单。`model_revision` 和 `dataset_revision` 应是可定位的版本，不只写 `latest`。

```text
model / model_revision / tokenizer_revision
dataset / dataset_revision / split / item_ids
prompt_template / few_shot_examples / chat_template
context_limit / truncation_policy / output_budget
temperature / top_p / seed / samples_per_item
tools / network_access / retries / timeouts
answer_extraction / scorer_version / invalid_output_policy
hardware / engine_version / dtype / quantization
```

例如旧模型只输出选项，新模型先推理 8,000 token 再选答案。新模型可能确实更有用，但这不是固定计算预算的比较。可以同时报告“相同预算”和“各自推荐配置”两组，别混在一张不加说明的表里。

超时、解析失败、拒答怎么计分也要事先定。只在成功返回的题目上算准确率，会奖励那些把难题变成超时的系统。[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 能统一部分协议，但仍需锁定 commit、task 配置和运行参数。

## Needle 测试：找到一条记录只是开始 {#3-needle}

<!-- path:step -->

先做一个很小的自拟任务：在很多条记录中找到 `target` 对应的值。我们把同一条证据移动到开头、中间、结尾，其他记录不变。

```python
def lookup_case(record_count, position, include_evidence=True):
    if type(record_count) is not int or record_count < 2:
        raise ValueError("Expected at least two record slots")
    if type(position) is not int or not 0 <= position < record_count:
        raise ValueError("Position must be inside the record slots")
    if type(include_evidence) is not bool:
        raise ValueError("Evidence flag must be boolean")
    records = [f"item-{index:04d}: value-{index:04d}" for index in range(record_count - 1)]
    evidence = "target: maple-47" if include_evidence else "unrelated: birch-82"
    records.insert(position, evidence)
    return "\n".join(records), "maple-47" if include_evidence else None

contexts = [lookup_case(9, position)[0] for position in (0, 4, 8)]
assert all(context.count("target: maple-47") == 1 for context in contexts)
assert all(set(context.splitlines()) == set(contexts[0].splitlines()) for context in contexts)
assert lookup_case(9, 4, False)[1] is None
```

这里只移动**记录槽位**，不是宣称文本正好有多少模型 token。实际运行前要用对应 tokenizer 计数，并确认截断没有把证据删掉。重复 filler 很多遍是容易控制的合成测试，不代表自然长文。

| 加一层难度 | 自拟测试 | 要排除的假解释 |
| --- | --- | --- |
| 位置 | 同一证据换位置 | 是否只擅长靠近末尾的线索？ |
| 多证据 | 查 `target` 的别名，再查别名对应值 | 是否只复制了局部字符串？ |
| 汇总 | 多处记录共同决定总数 | 是否能整合而不漏项、重复计数？ |
| 干扰 | 加相似 ID、过期值或引用 | 是否分得清目标与干扰项？ |
| 无答案 | 删除唯一证据 | 是否仍然猜出那个熟悉的答案？ |

RULER 扩展了单 needle 的测试范围，LongBench v2 则提供更接近真实长文任务的另一类证据。不要把某一张全绿的 needle 图当作“这个模型充分理解了全部上下文”。

## 用一张结果表区分能力和开销 {#4}

<!-- path:step -->

测试长度、证据位置和任务难度的组合；每格要有多个内容不同的样本。下面只是记录格式，不填虚构结果：

| 长度 / 位置 / 任务 | 样本数 | 正确率 | 无答案误答率 | 输入/输出 token | TTFT / 总延迟 |
| --- | --- | --- | --- | --- | --- |
| 短 / 中间 / 单证据 | 待测 | 待测 | 待测 | 待测 | 待测 |
| 长 / 中间 / 多证据 | 待测 | 待测 | 待测 | 待测 | 待测 |

这里 TTFT 是首 token 延迟。缓存命中、prefill、decode 和工具等待会影响不同部分，应单独记录。输出几乎为空的失败请求，可能延迟很低，但没有完成任务。

部署声称支持的最大长度、这套任务上还能保持质量的长度、以及满足延迟预算的长度，往往是三个不同的数。

## 多答对四题，值得换模型吗？ {#5}

<!-- path:step -->

200 道题，旧模型对 160 道，新模型对 164 道，只能先说样本上高了 2 个百分点。还不知道差异来自哪类题、是否稳定，也没算额外成本。

下面是一种可能的逐题结果。200 道题每道只进一格：

<div class="compact-table" markdown="1">

| 共 200 题 | 新模型答对 | 新模型答错 |
| --- | ---: | ---: |
| 旧模型答对 | 154 | 6 |
| 旧模型答错 | 10 | 30 |

</div>

多对的四题，其实是**改对十题，又改错六题**。先翻这十六题：假如新错的六题恰好都需要读附录里的更正，专门查这类报告的人未必愿意换，哪怕总分涨了。

保存每题成对结果，用[配对比较](metric-robustness.md#paired-comparison)估计不确定性；同一原始文档派生的题应按文档等合理单位分组，而不是假装每题独立。多次采样测生成波动，多次独立训练才测训练波动。

可以用下面两种计算检查不确定性。

<!-- path:result -->

若把新旧结果当成两组无关样本，2 个百分点差值的 95% 区间半宽约为 $1.96\sqrt{0.8\times0.2/200+0.82\times0.18/200}\approx7.7$ 个百分点，比差值本身大得多。

配对后，可以只看结果不一致的题。假设新模型改对 10 题、改错 6 题，净增正好 4 题。

<!-- path:result -->

精确 McNemar 检验的 p 值约为 0.45，这批题还不足以说明两者正确率不同。

提前约定主要指标、不能退化的切片与可接受成本。测试后才挑一个涨得最大的子集，很容易讲出一个并不稳定的故事。区间包含零不是等价证明，统计显著也不自动意味着值得上线。

## 数据污染与评估更新 {#6}

<!-- path:step -->

老题可能进入预训练、SFT、合成数据甚至 prompt 示例。检查完全重复与近似重复有用，但没找到重复不等于证明干净。时间切分也要核对实际训练和数据更新时间；换个日期标签不能消除答案泄漏。主流 benchmark 怎样被污染、怎样被做满，见[测试时计算：怎么读数字](../11-frontier/test-time-compute/measuring.md)。

以持续更新的测试为例，固定某个发布快照和日期窗口，避免把不同时间段的题目混成一个可比较的分数。对于模型声称的 cutoff，还应保留不确定性，不把它当可审计的全部训练清单。

最终留一套未用于改 prompt、调 judge 或选模型的 holdout。更新 benchmark 时，新旧系统一起重跑；否则“涨分”也可能只是试卷变了。这里的代码生成测试夹具，不会调用模型，更没有声称已经完成这些真实评估。
