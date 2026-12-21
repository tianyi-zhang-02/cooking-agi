# Design 02: knowledge-base answers you can verify

[中文](rag.md) · **English**

> Original exercise · No internal company documents.

## Define the task

Build question answering over course material. Documents change and access differs by user. Answers need usable citations; insufficient evidence should allow an “I don't know.” The first version takes no external actions.

“Connect a vector database” isn't the goal. The evidence must be authorized for this user, current for the question, and sufficient to support the answer.

**“When does registration close?”** A course event used to close on Friday. The organizers moved the deadline to Thursday at 6 pm. Search still ranks the old notice first, and the prompt has room for just one. That explains the Friday answer.

What if we sort by version number instead? A third notice says Wednesday, but it takes effect at 2 pm today. All three notices concern the same event and the reader can access them all. It’s noon.

<!-- widget:event-case -->

At noon, cite version 2. Version 1 is still searchable but has expired. Version 3 is visible but not yet in force. Filter by event and permission, then check which version applied at the time of the request. If two versions claim to be current and contradict each other, flag the conflict rather than letting a similarity score decide.

For one request, line up the retrieved version IDs, the exact prompt text, and the passage cited in the answer. If version 2 disappears between retrieval and the prompt, inspect reranking and truncation. If the prompt clearly says Thursday and the answer says Friday, investigate generation.

## Separate ingestion from answering

```mermaid
flowchart LR
 A["Documents, permissions, versions"] --> B["Chunk and index"]
 Q["Question and identity"] --> C["Authorized retrieval"]
 B --> C
 C --> D["Rerank and select evidence"]
 D --> E["Answer with citations"]
 E --> F["Support check / abstention"]
```

Apply permissions during retrieval where possible and check again before selecting evidence. Sending unauthorized text to the model and filtering the final answer is too late.

## Three choices

| Choice | Benefit | Cost and check |
| --- | --- | --- |
| Hybrid keyword and vector retrieval | Handles identifiers as well as paraphrases | Fusion rules, duplicates, candidate budget |
| Retrieve small chunks, then expand context | Precision with surrounding context | Version mismatches; recheck expanded material's permissions |
| Cite a specific version and passage | Readers can verify the claim | Retain versions or clearly report invalidated citations |

More evidence isn't automatically better. Set a context budget and check whether it covers the required facts instead of hiding retrieval gaps in extra text.

## Evaluate the stages

Write a small question set with required documents and facts: cross-passage questions, stale answers, unanswerable questions, and unauthorized material. Measure evidence retrieval, answer support, citation accuracy, appropriate abstention, and latency separately.

Don't treat one model generating questions, answers, and scores as independent validation. Keep a manually checked slice and attribute failures to retrieval, evidence selection, or generation.

## Challenge the design

<details><summary>Why can an answer be wrong after retrieving the right document?</summary><p>The chunk may miss the necessary passage, the version may be wrong, reranking may discard evidence, or generation may add an unsupported claim. Trace the stages before blaming model size.</p></details>

<details><summary>What happens to cached answers after access is revoked?</summary><p>Cache keys and read checks need authorization scope, document versions, and invalidation. A cache hit must not bypass access control.</p></details>

Foundations: [retrieval](../../04-search/README.en.md) · [evaluation](../../07-evaluation/README.en.md). This is a design to discuss, not the only implementation.
