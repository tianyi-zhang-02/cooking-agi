# Retrieval, memory and agents

[中文](agents.md) · **English**

Paste `attention mask shape mismatch` into a search box. The first hit quotes the error word for word, but it's for an old version. The fix you need is filed under mask broadcasting. Follow that one search through three notes:

1. [BM25: why does the old note win?](../04-search/tfidf-and-bm25.en.md#mask-keywords) Count the matching terms in four notes and see how much the rare word `mismatch` is worth.
2. [Dual encoders: what if the wording is different?](../04-search/dual-encoder.en.md#mask-vectors) Score the same four notes with dot products. Which one enters the top three, and which drops out?
3. [Hybrid retrieval and reranking: which two notes get a closer read?](../04-search/hybrid-and-reranking.en.md#mask-shortlist) Combine the lists and see which useful explanation still misses the cut.

Building a search service? Try [vector indexes](../04-search/vector-indexes.en.md) next. Finding the right document but giving the wrong answer? Follow [the evidence through RAG](../04-search/rag-evidence.en.md). You can also go straight to [memory](../02-memory/memory-lifecycle.en.md) or [how agents use tools](../10-agents/tools-and-skills.en.md).

<!-- widget:topic-index -->
