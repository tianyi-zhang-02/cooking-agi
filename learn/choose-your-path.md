# 按目标找路线

**中文** · [English](choose-your-path.en.md)

按你现在的目标找资料：基础入门、检查自己、读论文、看懂一个完整系统，或者补一个专题。每条路线都列了起点和建议练习。

<nav class="study-route goal-route" aria-label="按目标选择阅读路线">
<a href="#getting-started"><small>先建立理解</small><strong>我刚开始学 ML / LLM</strong><span>从一个预测问题，到 Transformer</span></a>
<a href="#check"><small>检查自己</small><strong>我想知道自己懂了多少</strong><span>笔记里的问题，和要写出来的代码</span></a>
<a href="#research"><small>读懂研究</small><strong>我想看懂论文和实验</strong><span>机制、比较条件、复现与局限</span></a>
<a href="#projects"><small>看懂系统</small><strong>我想看一个完整系统怎样运转</strong><span>跟一次请求走一遍，再讨论设计与取舍</span></a>
<a href="#topics"><small>只看感兴趣的</small><strong>我只想补一个专题</strong><span>后训练、评估、RAG、多模态、推理……</span></a>
</nav>

已经熟悉的部分可以跳过。这些笔记主要覆盖 ML / LLM 和 MLE / research 相关内容，其他岗位需要另补对应领域的知识。

## 刚开始学：先弄懂一次计算 {#getting-started}

没学过机器学习？从[两张咖啡店小票](start-small.md)开始，用纸笔算出第三单要等多久。能说清模型改了哪个数、怎么知道改得好不好，就可以接着看[从线性模型到神经网络](../00-foundations/from-linear-to-neural.md)。

1. [Tokenization](../00-foundations/core/tokenization.md)：一句话怎样变成模型的输入。
2. [Transformer 图解](../00-foundations/transformer-lab.md)：沿着一小段输入，看 Attention、FFN 和残差怎样接起来。
3. [训练基础](pretraining/README.md)：预测错了以后，loss 怎样让参数发生变化。

**读完试一试：**拿一句短句，讲清输入怎样变成预测，以及 loss 怎样参与参数更新。再用 [PyTorch 小实验](../00-foundations/pytorch/README.md)对照计算过程。模型家族、MoE 和分布式训练可以之后再看。

<span id="applications"></span>

<span id="interviews"></span>

## 检查自己：先找出卡在哪 {#check}

准备机器学习工程师面试？[MLE 面试复习路线](mle-interview.md)用同一页推荐串起模型、代码、系统设计和实验，最后换成你自己的项目练一遍。

同一个活动助手，为什么答错了报名时间？为什么只回了几个字也要等很久？前一个问题可以跟着[大模型面试](llm-interview.md)查，后一个去看[推理部署](inference-serving.md)。

[自测题](self-check.md)把笔记里的问题按学习线排好。先不看笔记回答，再展开参考答案；没有现成答案的，答案就在那篇笔记里。

1. **说不清原理**：选一条线的题，先用一个例子讲给自己听，再看答案。
2. **原理懂，代码写不出来**：沿[从公式到代码](README.md#track-code)这条线练，重点核对 shape、mask、梯度和边界条件。
3. **会写，但放不进一个系统**：做一道[系统设计题](system-design/README.md)，先写需求和预算。

**练习建议：**独立答完一道题，再改一个条件重新回答。

## 读研究：弄清它到底改了什么 {#research}

这条路线适合了解 Transformer、想进一步读论文或模型报告的人。重点是理解作者改了什么、实验能支持什么结论；Research Scientist / Research Engineer 的岗位要求仍以具体团队为准。

1. [架构组件](../00-foundations/deep-dives/README.md)：先找到论文改的是哪个部件，不熟的机制单独补。
2. [模型家族](../00-foundations/model-families/README.md)：带着同一组问题比较设计，而不是记版本名字。
3. [评估基础](../07-evaluation/README.md)：看比较对象、数据、指标和消融，分清结果支持什么。

**读完试一试：**用一页纸概括问题、方法、实验结果和待验证的疑问。能复算的例子自己算一遍；只做了局部验证，就说明验证范围。对后训练感兴趣，可以继续看[原理](../05-post-training/README.md)。

## 看懂系统：先让一条路径走通 {#projects}

想沿同一条系统主线深入，读[一个上线的 ML 系统](README.md#track-production)这条线：从推荐结果到数据和实验，再拆服务、容量与故障。可以只读与你当前问题有关的一段。

想看框架里实际怎样跑，读[运行时与源码](README.md#track-runtime)：从一张请求地图走进 vLLM、SGLang 和 NeMo RL。

**动手试一试：**挑一次请求，改一个条件。例如，删掉支持答案的文档，或中断训练后恢复，说出系统会怎样处理。想自己设计一个，可以做[系统设计题](system-design/README.md)。

## 只想补一个专题，直接过去 {#topics}

下面按主题列出入口，各专题内有更详细的阅读顺序。

<div class="worked-table" markdown="1">

| 你关心的内容 | 从这里进入 |
| --- | --- |
| 模型基础与架构 | [核心机制](../00-foundations/core/README.md) · [组件与模型家族](../00-foundations/model-families/README.md) |
| 数据与训练 | [数据和反馈](../01-data-and-feedback/README.md) · [预训练与训练工程](pretraining/README.md) |
| 强化学习与后训练 | [Deep RL](../05-post-training/deep-rl/README.md) · [SFT / RLHF / 蒸馏](../05-post-training/README.md) |
| 评估是否可信 | [指标与实验](../07-evaluation/README.md) · [LLM-as-a-Judge](../07-evaluation/llm-as-a-judge/README.md) |
| 图片怎样接进语言模型 | [多模态](../03-multimodal-learning/README.md) |
| 检索与长期状态 | [搜索与检索](../04-search/README.md) · [记忆](../02-memory/README.md) |
| 工具与智能体 | [Agents](../10-agents/README.md) · [Personal AGI](../09-personal-agi/README.md) |
| 推理速度、成本与可靠性 | [推理](inference/README.md) · [AI 系统](../06-systems/README.md) · [模型体验](../08-model-experience/README.md) |
| 芯片、GPU、CUDA 与集群 | [AI 基础设施（AI infra）](../12-infra/README.md) |
| 感知、机器人与自动驾驶 | [从像素到动作](../13-embodied/README.md) |
| 还在变化的方向 | [前沿](../11-frontier/README.md)：世界模型、递归自我改进（RSI）、测试时计算（test-time compute）、用 RL 训练 agent、机制可解释性和扩散语言模型（dLLM） |

</div>

只想查某个词，点顶部搜索或按 `/`。中文、英文术语都可以试试。

## 想看全貌，或以后接着读 {#all-notes}

全部内容都在[基础与原理](README.md)里，旁边是[编年史](technology-timeline.md)和[自测题](self-check.md)。路线只是不同的阅读顺序，指向同一份文章。

右上角 **中文 / EN** 可以切换同一篇文章的语言。点标题下的「收藏本页」保存文章，之后在「我的阅读」里找回收藏和最近读过的页面。记录只在当前浏览器，换设备前可以在「设置」里导出备份。

内容还在继续补，哪些已写、哪些待核对，见[覆盖与待办](coverage.md)。
