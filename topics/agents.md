# 检索、记忆与 Agent

**中文** · [English](agents.en.md)

把 `attention mask shape mismatch` 粘进搜索框，第一条一字不差，却是旧版本的报错记录。真正能修好代码的那篇，标题只写了 mask 的广播规则。拿这一次搜索读三篇：

1. [BM25：为什么旧记录排第一？](../04-search/tfidf-and-bm25.md#mask-keywords) 数数四篇笔记各命中哪些词，看看少见的 `mismatch` 值多少分。
2. [双塔：没用原词，怎么也能找到？](../04-search/dual-encoder.md#mask-vectors) 给同样四篇笔记换一把尺子。算四个点积，看看哪篇进了前三，哪篇掉了出去。
3. [混合检索与重排：只够细读两篇，选哪两篇？](../04-search/hybrid-and-reranking.md#mask-shortlist) 把两份名单并起来算名次，再看有没有漏掉另一篇管用的解释。

想自己搭检索库，可以接着看[向量索引](../04-search/vector-indexes.md)；如果已经找对了文档却还是答错，看 [RAG 的证据链](../04-search/rag-evidence.md)。只对[记忆](../02-memory/memory-lifecycle.md)或 [Agent 怎样用工具](../10-agents/tools-and-skills.md)感兴趣，可以直接从那里读。

<!-- widget:topic-index -->
