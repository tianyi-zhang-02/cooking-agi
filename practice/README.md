# 工程实践

<span id="_1"></span><span id="_2"></span><span id="_3"></span><span id="_4"></span><span id="_5"></span><span id="rag"></span>

**中文** · [English](README.en.md)

<p class="area-lead" data-area-home>这里从具体项目出发，讲数据、模型、服务和评估怎样组成一个系统，以及为什么这样设计。可以先读讲解，有空再动手。</p>

## 你想做哪一件事？ {#what-are-you-trying-to-do}

<div class="area-start">
<section><p class="area-start-label">第一个小项目</p><h3><a href="web-lab/README.md">小项目入门</a></h3><p>看一次改笔记怎样变成发布的页面，再把网页、API 和数据库接起来。会一点 Python 就够，不需要 GPU。</p><p class="area-start-links"><a href="web-lab/README.md">开始做</a></p></section>
<section><p class="area-start-label">看懂整套系统</p><h3><a href="ml-system/README.md">完整 ML 系统</a></h3><p>内容更新、模型训练和在线请求是三条时间线。分别跟一遍，看每一步交给下一步什么。</p><p class="area-start-links"><a href="ml-system/README.md">从数据到用户</a><a href="../14-production-ml-and-recs/README.md">Production ML</a><a href="../15-ai-infrastructure-and-distributed-systems/README.md">AI Infra</a></p></section>
<section><p class="area-start-label">自己设计一个</p><h3><a href="../learn/system-design/README.md">系统设计</a></h3><p>先写需求和预算，画一个方案，再改一个条件，看哪里要跟着变。</p><p class="area-start-links"><a href="../learn/system-design/feed.md">Feed</a><a href="../learn/system-design/rag.md">RAG 助手</a><a href="../learn/system-design/memory.md">长期记忆</a></p></section>
</div>

想沿一个方向系统读下去，可以看[系统学习路线](learning-routes.md)或[项目路线](../learn/choose-your-path.md#projects)。

## 跟着一个项目走 {#follow-a-project}

每个项目都是一条学习线，站按阅读顺序排。每一篇顶部都写着它在第几站、先读什么、下一站是什么。推荐系统结合公开代码，其余项目从小规模教学实现开始。

<!-- widget:track-map-projects -->

<span id="system-design"></span>

## 模型周围的系统 {#the-system-around-the-model}

模型训好、有人开始用以后，周围还有什么：数据和请求、容量和故障、底下的运行链路，以及说得清理由的设计。先自己提一个方案，再对照项目里是怎么处理的。

<!-- widget:track-map-systems -->

## 从一个症状找入口 {#pick-a-question}

出了问题，想知道该去哪里查。

<ul class="symptoms">
<li><span class="symptom">模型离线不错，线上为什么没收益？</span><span class="symptom-start"><a href="../14-production-ml-and-recs/README.md">Production ML 与推荐</a><small>召回漏斗、特征可用时间、负采样与实验切片</small></span></li>
<li><span class="symptom">请求多了，怎样保证服务和训练不乱？</span><span class="symptom-start"><a href="../15-ai-infrastructure-and-distributed-systems/README.md">AI Infra 与分布式系统</a><small>请求栈、KV 预算、排队、扩容、训练归一化与恢复</small></span></li>
<li><span class="symptom">学过模型，但不知道完整产品有哪些环节</span><span class="symptom-start"><a href="ml-system/README.md">完整 ML 系统</a><small>三条时间线、数据与服务接口、模块验收和团队分工</small></span></li>
<li><span class="symptom">想弄清 GPU、多卡训练和 RL 框架怎么接起来</span><span class="symptom-start"><a href="../06-systems/mlsys-llmsys-map.md#learning-route">ML / LLM 运行链路</a><small>从 CPU / GPU 执行到 Megatron、集群与异步 RL，不需要先租 GPU</small></span></li>
<li><span class="symptom">想把原理对应到开源库，知道慢了或训坏了怎么查</span><span class="symptom-start"><a href="runtime-reading/README.md">源码拆解</a><small>Prefill / decode、vLLM / SGLang 调度、NeMo RL 更新与训练稳定性</small></span></li>
<li><span class="symptom">写过代码，但还没把网页、服务和自动检查接起来</span><span class="symptom-start"><a href="web-lab/README.md">小项目入门</a><small>静态站、CI/CD、请求、数据保存与失败提示</small></span></li>
<li><span class="symptom">拿到需求，不知道从哪一步设计</span><span class="symptom-start"><a href="../learn/system-design/README.md">系统设计</a><small>先明确目标和约束，再比较组件、成本与失败处理</small></span></li>
<li><span class="symptom">好内容没有被推荐出来</span><span class="symptom-start"><a href="recommender-systems/README.md">推荐系统拆解</a><small>是没召回、被过滤，还是排序靠后</small></span></li>
<li><span class="symptom">资料搜到了，回答还是错的</span><span class="symptom-start"><a href="rag/README.md">RAG 知识库</a><small>资料是否有效，模型是否看到、用对了它</small></span></li>
<li><span class="symptom">loss 降了，实际表现却没变好</span><span class="symptom-start"><a href="post-training/README.md">后训练实验</a><small>训练目标是否合适，评估是否漏掉了问题</small></span></li>
</ul>

推荐、RAG 和后训练这三类项目都要处理数据、成本和评估，但检查方法并不相同。例如，推荐中没有点击不一定是不喜欢；知识库中找不到依据，就不能肯定地给出答案。读的时候可以对照这些差别。

## 先跑几个小例子 {#run-the-small-examples}

准备部署模型，可以先读[一次 LLM 请求怎样跑完](../06-systems/llm-serving.md)：请求排队、长输入分块、取消请求后的清理，以及增加副本或拆分模型的条件。

在仓库根目录运行，不需要 GPU 或 API key：

```bash
python3 practice/rag/code/evidence_pipeline.py
python3 practice/post-training/code/experiment_checks.py
python3 practice/post-training/code/training_contracts.py
```

这些程序验证小例子的规则和数值，不代表训练或部署过完整模型。需要补原理，回[基础与原理](../learn/README.md)；想练单个函数、ML 问答或算法题，去[面试准备](../interview/README.md)。

## 加入我们！ {#join-us}

调试时卡在哪里、试过哪些办法、最后怎么找到原因，都可以写下来。实验没得到预期结果也没关系，讲清楚过程同样有帮助。参与方式见[贡献指南](../CONTRIBUTING.md)。

这里只使用公开代码、论文和合成数据。公开项目的行为、本站教学设计、真正测量过的结果会分开说明，不放公司内部项目或私有数据。
