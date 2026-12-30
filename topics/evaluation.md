# 评测

**中文** · [English](evaluation.en.md)

**第一次做评测，先读这三篇。**

1. [什么算做对了？](../07-evaluation/README.md) 助手说酒店订好了，订单上的入住日期却不对。哪些地方看回复就能查，哪些必须看订单？
2. [为什么错答案反而得分高？](../07-evaluation/text-metrics.md#same-departure) 拿关于同一班车的三种回答，亲手算一遍 BLEU、ROUGE 和词错误率，看看它们各自在数什么。
3. [新模型多答对四题，要换吗？](../07-evaluation/benchmark-protocols.md) 在同一批题上比两个模型。除了看总数，还要看它改对了哪几题、又把哪几题改错了。

有了自己的评测结果，再按遇到的问题往下读：平均分涨了但某类用户体验变差，看[分组比较](../07-evaluation/metric-robustness.md#population-mix)；让模型代替人打分前，先看[怎样校准 judge](../07-evaluation/llm-as-a-judge/calibration.md)。

<!-- widget:topic-index -->
