# Static Clustered Batch HNSW

This research compares two static, batch-built HNSW layouts on the same 100k-vector dataset.

## Method

Both runs use:

```text
dataset_size = 100000
dim = 1024
distance = cosine
seed = 42
k = 1
```

The normal baseline is the existing partitioned HNSW:

```text
dataset -> 8 input-order partitions -> search all 8 partitions -> merge
```

The clustered variant is static and batch-built:

```text
dataset -> k-means -> 8 clusters -> 8 inner HNSW indexes
query -> rank centroids -> search only rank-1 cluster
```

The benchmark starts with `m=16`, `ef_construction=64`, `ef_search=32`. If the first-cluster recall is below `80%`, it retries stronger fixed parameter sets and records every attempted row in [comparison.csv](/home/kratess/projects/infret/research/hnsw/static-clustered-batch/comparison.csv:1).

Run:

```bash
make -f research/hnsw/static-clustered-batch/Makefile all
```

## Result

Selected attempt:

```text
m = 16
ef_construction = 64
ef_search = 32
```

| method | searched | recall | qps | elapsed |
| --- | ---: | ---: | ---: | ---: |
| normal all partitions | 8 partitions | 99.320% | 1,574.55 | 63.510s |
| clustered first cluster | 1 cluster | 97.983% | 13,585.37 | 7.361s |

The first-cluster query is `8.63x` faster in this run while staying well above the `80%` recall target.

The all-cluster winner-rank distribution for the selected params is:

| centroid rank | query result distribution |
| ---: | ---: |
| 1 | 98.061% |
| 2 | 1.332% |
| 3 | 0.150% |
| 4 | 0.109% |
| 5 | 0.107% |
| 6 | 0.094% |
| 7 | 0.081% |
| 8 | 0.066% |

## Conclusion

For this static batch-built dataset, queries only on the first cluster gave the expected results.
Indeed 98.061% of nodes are condensed in the first cluster, thus the recall should be circa 0.98061 * 99.320 = 97.3941852 that is circa 97.983%.
For the time there is an improvement in speed as well as we dont search in the all partitions, so roughly 63.510s / 8 = 7.93875 so circa 7.361s.