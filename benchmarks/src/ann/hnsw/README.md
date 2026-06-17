# HNSW Benchmarks

This folder contains benchmarks for HNSW insert and search behavior.

The generated CSV files are in `benchmarks/src/ann/hnsw/results/`.
The generated plots are in `benchmarks/src/ann/hnsw/plots/`.

## Run

Run everything:

```bash
make -f benchmarks/src/ann/hnsw/Makefile all
```

Run only search benchmarks:

```bash
make -f benchmarks/src/ann/hnsw/Makefile search-all
```

Run only insert benchmarks:

```bash
make -f benchmarks/src/ann/hnsw/Makefile insert-all
```

Regenerate plots from existing CSV files:

```bash
make -f benchmarks/src/ann/hnsw/Makefile plot-all
```

Run one custom search:

```bash
make -f benchmarks/src/ann/hnsw/Makefile custom-search
```

Run the clustered static search analysis:

```bash
make -f benchmarks/src/ann/hnsw/Makefile clustered-search
```

Render the clustered winner-rank plot from an existing summary CSV:

```bash
make -f benchmarks/src/ann/hnsw/Makefile plot-clustered-search
```

## Basic Terms

`recall` means "how often search found the exact vector that was inserted".

For example, `recall=88%` means 88 out of 100 queries returned the expected vector.

`qps` means "queries per second". Higher is faster.

Usually there is a tradeoff:

```text
higher recall = slower search
lower recall  = faster search
```

## What `m` Means

In these benchmark files, `m` is the number of selected neighbors, named `def_neighbours` in the code.

When the benchmark runs `m=16`, it actually uses:

```text
def_neighbours = 16
max_neighbours = 32
max_neighbours_level0 = 64
```

The rule is:

```text
def_neighbours = m
max_neighbours = 2 * m
max_neighbours_level0 = 4 * m
```

This matters when comparing custom runs. A custom run with:

```text
def_neighbours=8
max_neighbours=16
max_neighbours_level0=32
```

is an `m=8` run, not an `m=16` run.

## Distances

The benchmarks use normalized vectors.

For normalized vectors, `cosine`, `dot`, and `euclidean` usually rank neighbors in almost the same order. Their timings can still differ because the code uses different math kernels for each distance.

`manhattan` is different. In the current code it does not use SIMD, so it is much slower. AVX / AVX2 (256-bit): Holds 8 f32 values so we expect these results.

Current 100k insert time by distance:

| segments | cosine | dot | euclidean | manhattan |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 27.69s | 24.68s | 25.54s | 92.66s |
| 8 | 4.66s | 4.15s | 4.16s | 11.08s |

Main point: Manhattan is slower here because the implementation does more plain per-value work.

## Segments

Segments split the index into multiple smaller HNSW indexes.

With `segments=1`, there is one big graph.

With `segments=8`, there are eight smaller graphs. Insert is faster because the benchmark can build those smaller graphs in parallel.

Current 100k insert time:

| m | 1 segment | 8 segments |
| ---: | ---: | ---: |
| 4 | 13.47s | 2.24s |
| 8 | 28.34s | 4.61s |
| 12 | 41.83s | 5.92s |
| 16 | 57.18s | 7.34s |

Search is different. A query searches every segment and then merges the results.

So with `segments=8`, one user query becomes eight internal HNSW searches. This is why queries per second are lower.

Example at 100k vectors, `m=8`, `ef_search=32`:

```text
1 segment: recall=41.674%, qps=25,536.93
8 segments: recall=88.372%, qps=3,272.04
```

The 8-segment index is slower, but recall is higher. That happens because each segment is much smaller, so the same `ef_search` explores a larger part of each segment. The segment that owns the query vector only needs to find that exact vector; if it does, that result has distance zero and wins the final merge.

Important: this is not the same as comparing two normal single-graph HNSW indexes. It compares one large graph with eight smaller graphs searched together.

## Clustered Search

The clustered search experiment is similar to segments, but segment membership comes from `k-means` instead of input order.

Build uses one batch insert only:

```text
dataset -> k-means -> 8 clusters -> 8 inner HNSW indexes
```

Querying still searches every cluster. The experiment does not prune clusters yet.

For each query it:

```text
1. ranks clusters by centroid distance
2. searches all clusters
3. merges all results
4. records the centroid-rank of the cluster that produced the top result
```

The output plot shows how often the winning result came from rank 1, rank 2, rank 3, and so on. That is the signal for whether future cluster pruning is plausible.

Current 100k search by `m`:

| m | 1 segment recall | 1 segment qps | 8 segment recall | 8 segment qps |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 20.954% | 50,435.76 | 50.365% | 6,001.76 |
| 8 | 41.674% | 25,536.93 | 88.372% | 3,272.04 |
| 12 | 58.868% | 16,827.64 | 97.514% | 2,191.06 |
| 16 | 71.929% | 12,794.37 | 99.320% | 1,728.73 |

## Parameters

Higher `m` makes the graph denser.

That usually means:

```text
higher m = better recall, slower insert, slower search
```

Higher `ef_search` makes search look harder before it gives up.

That usually means:

```text
higher ef_search = better recall, lower qps
```

Current 100k search with `m=8`:

| ef_search | 1 segment recall | 1 segment qps | 8 segment recall | 8 segment qps |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 23.560% | 69,147.91 | 55.597% | 11,110.56 |
| 16 | 31.681% | 42,231.50 | 73.495% | 5,975.87 |
| 32 | 41.674% | 25,558.86 | 88.372% | 3,275.95 |
| 64 | 54.551% | 14,012.65 | 96.873% | 1,773.95 |

Higher `ef_construction` makes insert spend more effort building better graph links.

That usually means:

```text
higher ef_construction = better recall, slower insert
```

At 100k vectors with `m=8` and `ef_search=32`:

```text
1 segment: ef_construction 8 -> 64 raises recall from 32.806% to 41.674%
8 segments: ef_construction 8 -> 64 raises recall from 59.873% to 88.372%
```

## Common Surprises

Small datasets can show 100% recall. That does not mean the same settings will work at 100k or 1M vectors. Small graphs are easier to search.
