# Too many vectors: searching faster without losing too much

[中文](vector-indexes.md) · **English**

> Reading time: ~10 min · Last reviewed: 2026-10

“I forgot my password. How do I recover it?” One page explains how to reset it. Another says you need it to change your profile picture. Two dot products tell us which page ranks first. What if we have 10 million 768-dimensional vectors?

Run an exact search for comparison. If the reset page wins but disappears when we switch indexes, the new index might have skipped it or overestimated its distance. If the profile page wins even in exact search, a perfect index would reproduce the mistake.

**Approximate nearest-neighbor search (ANN)** can save time or space at the risk of missing some exact neighbors. See [dual encoders](dual-encoder.en.md) for how we got the vectors. The numbers here are teaching examples, not benchmarks.

## Start with memory and a consistent comparison {#1-start-with-memory-and-a-consistent-comparison}

<!-- path:step -->

At four bytes per float32, one vector takes $768\times4=3072$ bytes. For the whole collection, the vectors alone take:

$$
10^7\times768\times4=30{,}720{,}000{,}000\ \text{bytes}\approx28.61\ \text{GiB}.
$$

That excludes IDs, index structures, metadata, replicas, and query buffers. We'll use the same accounting when we calculate compression.

Before comparing indexes, fix the embedding version, collection, filters, and metric. Cosine similarity is not an ordinary dot product. For nonzero vectors normalized to unit length:

$$
\|\hat q-\hat x\|_2^2=2-2\hat q^\top\hat x.
$$

Maximum inner product and minimum squared L2 then give the same ranking. Handle zero vectors separately. If vector norms carry information in the training objective, do not silently remove it to use cosine search. [Faiss metric documentation](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)

## IVF: choose regions before searching their contents {#2-ivf-choose-regions-before-searching-their-contents}

<!-- path:step -->

First, try computing fewer distances. An inverted file index (IVF) groups vectors into clusters and keeps a list for each one. Compare the query with the cluster centers, then scan only the lists you select. `nlist` counts all clusters; `nprobe` controls how many you search. [Faiss index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

Take a smaller collection: one million vectors split evenly across 1,000 clusters. Probing ten lists scans $10\times1000=10{,}000$ vectors, just 1% of the collection. That doesn't imply a 100× speedup. Selecting clusters and keeping track of the top k still take time. Real lists vary in size, so even the fraction scanned is only roughly `nprobe / nlist`.

```text
The same query q
  ├─ nprobe = 1 → scan nearest cluster A
  └─ nprobe = 2 → scan clusters A and B
                              ↑
                   the nearest vector may sit at B's edge
```

In the diagram, the query $(252,128)$ is about 104 units from the center of A and 120 from the center of B. With one probe we'd pick A. Now compare the closest point in each cluster:

- In A, $(204,112)$ is $\sqrt{48^2+16^2}\approx50.6$ units away.
- At the edge of B, $(288,136)$ is $\sqrt{36^2+8^2}\approx36.9$ units away.

<!-- widget:step-ivf -->

Suppose the point in B is the reset page. No amount of precision inside A will find it. Raise `nprobe` from 1 to 2 and the reset page wins, at the cost of scanning one more list. IVF-Flat still stores all 3,072 bytes per 768-dimensional float32 vector. Can we save space too?

## PQ: store IDs, but do not measure distances between IDs {#3-pq-store-ids-but-do-not-measure-distances-between-ids}

<!-- path:step -->

With **product quantization (PQ)**, split 768 dimensions into 64 parts of 12 dimensions each. From training samples, learn a separate codebook of 256 representative vectors (codewords) for each part. Store only the nearest codeword's ID. Each ID takes 8 bits, so 64 IDs fit in 64 bytes. The $3072/64=48$-fold reduction applies only to the vectors.

How do you compare a query with a list of IDs? Asymmetric distance computation (ADC) leaves the query intact and compares it with the vector reconstructed from the codewords. Squared L2 distances add across parts. Symmetric distance computation (SDC) quantizes the query too. The difference is which sides are quantized, not whether you use a lookup table. [PQ paper, Sections II–III](https://doi.org/10.1109/TPAMI.2010.57)

Shrink the query to four dimensions: `[1, 2 | 3, 4]`. Each part has three codewords, numbered from zero. Change just the first ID and see what happens to the distance:

<div class="compact-table" markdown="1">

| Code | Reconstruction | Sum of squared distances |
| --- | --- | --- |
| `[1, 1]` | `[1, 1, 3, 3]` | `(0² + 1²) + (0² + 1²) = 2` |
| `[2, 1]` | `[4, 4, 3, 3]` | `(3² + 2²) + (0² + 1²) = 14` |

</div>

The code below demonstrates ADC only. It neither trains codebooks nor selects the nearest codeword for a given input. The IDs aren't bit-packed.

```python
def adc_squared_distance(query_parts, codebooks, codes):
    if not (len(query_parts) == len(codebooks) == len(codes)):
        raise ValueError("one query part and code per codebook required")
    total = 0.0
    for query_part, codebook, code in zip(query_parts, codebooks, codes):
        if not isinstance(code, int) or not 0 <= code < len(codebook):
            raise ValueError("invalid code")
        center = codebook[code]
        if len(query_part) != len(center):
            raise ValueError("dimension mismatch")
        total += sum((value - centroid) ** 2
                     for value, centroid in zip(query_part, center))
    return total


query_parts = [[1.0, 2.0], [3.0, 4.0]]
codebooks = [
    [[0.0, 0.0], [1.0, 1.0], [4.0, 4.0]],
    [[0.0, 0.0], [3.0, 3.0], [5.0, 5.0]],
]
assert adc_squared_distance(query_parts, codebooks, [1, 1]) == 2.0
assert adc_squared_distance(query_parts, codebooks, [2, 1]) == 14.0
```

The second part contributes 1 both times. Compute it once. In the diagram we split the query without quantizing it, tabulate distances from each part to its codewords, then look up and sum entries for each stored code.

<!-- widget:step-pq -->

**The IDs themselves carry no geometry.** Relabel a codebook and update the stored IDs consistently: reconstructions and ADC distances stay unchanged, while Hamming distances between the binary IDs may change. [Polysemous Codes](https://arxiv.org/abs/1609.01882) specifically learns a code assignment suitable for Hamming prefiltering. Ordinary PQ IDs do not acquire that property automatically.

## IVF-PQ introduces two sources of approximation {#4-ivf-pq-introduces-two-sources-of-approximation}

<!-- path:step -->

Scan the same ten lists in the million-vector collection. For those 10,000 vectors of 768 dimensions, IVF-Flat stores $10{,}000\times3072$ bytes, about 29.3 MiB. IVF-PQ stores $10{,}000\times64=640{,}000$ bytes, or 625 KiB, of codes. These are sizes, not measured memory traffic. They exclude IDs, codebooks, and lookup tables.

A common IVFADC design uses the cluster center twice. For a vector $x$ in a cluster centered at $c$, PQ encodes the offset $x-c$, called the **residual**. To estimate the squared distance, compare $q-c$ with the reconstructed residual. [PQ paper, Section IV](https://doi.org/10.1109/TPAMI.2010.57)

| Failure | Concrete example | How to isolate it |
| --- | --- | --- |
| Not scanned | The reset page is in B. We scanned only A. | Hold the codes fixed and increase `nprobe` |
| Distance misestimated | We scanned both pages, but quantization put the profile page first | Rescore the same pages using the original vectors |
| Wrong even with exact search | The profile page wins a full scan without quantization | Inspect relevance labels and embeddings |

In the second case, keep both pages and rescore the original vectors. The reset page wins again. Keep only the profile page and there's nothing to reorder. A larger shortlist costs work, and the originals need storage and reads. Recomputing a distance is different from having a [cross-encoder read the query and document together](hybrid-and-reranking.en.md).

## Choosing between Flat, HNSW, and IVF-PQ {#5-choosing-between-flat-hnsw-and-ivf-pq}

<!-- path:step -->

[HNSW](https://arxiv.org/abs/1603.09320) searches a layered neighbor graph, navigating sparse upper layers before exploring more densely below. It does not require PQ compression, and its graph has its own memory cost.

Consider three parameters separately. `M` controls graph connectivity: larger means a denser graph and more memory. In [pgvector v0.8.7](https://github.com/pgvector/pgvector/blob/v0.8.7/src/hnsw.h#L126-L127), upper layers allow up to `M` neighbors per node, while the base layer allows `2M` (32 when `m=16`).

`efConstruction` controls how many candidates to keep while building the graph. Increasing it usually buys a better graph at the cost of a slower build. The query-time `ef` (often called `efSearch`) controls how many candidates to keep during search. Raising it usually improves recall at the cost of latency, without a rebuild. In pgvector these are `m`, `ef_construction` and `hnsw.ef_search`, with defaults 16, 64 and 40 ([pgvector documentation](https://github.com/pgvector/pgvector#hnsw), v0.8.7, checked 2026-10-16).

| Option | Why try it first? | What still needs checking? |
| --- | --- | --- |
| Flat | A modest collection, efficient batching, or an exact baseline | Full-scan latency, throughput, and memory; exact does not always mean slowest in practice |
| HNSW | Low-latency in-memory search | Graph memory, construction, and search width; deletion behavior depends on the implementation |
| IVF-Flat | Isolate the effect of searching fewer regions | List imbalance, `nprobe`, and tail latency |
| IVF-PQ | Vector storage is the main constraint | Code length, quantization error, representative training samples, and refinement costs |

These are starting points for experiments, not mandatory transitions at a particular collection size. Hardware, concurrency, filtering, and update frequency can change the answer. A batched Flat scan is essentially one large matrix multiplication and can make good use of the hardware's compute capacity. That is why exact search is not always slowest. For ways to distinguish compute limits from bandwidth limits, see [Performance: the roofline](../12-infra/performance.en.md#roofline).

<span id="6-ann-recall-is-not-task-relevance-recall"></span>

## ANN recall is not task relevance recall {#ann-vs-task-recall}

<!-- path:step -->

Score the same results twice. Here A and B denote result sets, not clusters: A is the exact top ten and B the approximate top ten. ANN recall is `|A ∩ B| / 10`. For a nonempty set R of documents labeled relevant, relevance Recall@10 is `|R ∩ B| / |R|`.

<!-- path:result -->

Suppose only one page explains how to reset a password. It ranks tenth in exact search, but approximate search replaces it with the profile page. The other nine match, so ANN recall is $9/10=90\%$. We lost the one useful page. Relevance Recall@10 is $0/1=0$.

What if the reset page never made the exact top ten? Reproduce all ten neighbors perfectly and ANN recall reaches 100%, yet relevance Recall@10 is still zero. Check that the page was indexed and inspect its representation before tuning the index.

Fix a query set and collection snapshot, sweep index parameters, and record:

- ANN recall and labeled relevance metrics;
- p50 / p95 / p99 latency, throughput, peak memory, and build time;
- result counts after strict filters, plus rare-topic and short-query performance;
- consistency between the index and metadata after embedding updates, document additions, and deletions.

Access controls change the eligible collection, so apply the same permissions to the exact baseline. Do not send unauthorized text to the model and rely on a prompt to keep it secret.

What if we find the right document but still give the wrong answer? In the [booking cancellation example](rag-evidence.en.md), two notices have the same title. Under one policy there's still time to cancel. Under the other it's already too late.
