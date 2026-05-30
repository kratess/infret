# Multiple Rebuild Test

This folder is a small test to check whether rebuilding the same HNSW index many times with different random seeds can meaningfully improve recall when `m` is low.

## Goal

The question is:

```text
If we keep the same dataset and search settings,
but rebuild the index 10 times with different seeds,
can we get a much better result just from randomness?
```

The current test uses:

```text
distance = cosine
dataset_size = 100000
dim = 1024
segments = 1
ef_construction = 64
ef_search = 32
k = 1
m = 8
```

For `m=8`, that means:

```text
def_neighbours = 8
max_neighbours = 16
max_neighbours_level0 = 32
```

## Result

The combined file is [m8_100k_combined.csv](/home/kratess/projects/infret/research/hnsw/multiple-builds/m8_100k_combined.csv:1).

Across 10 rebuilds with different seeds:

```text
best recall   = 42.288%
worst recall  = 34.590%
average recall= 40.485%
average qps   = 23,504.08
```

The normal benchmark row for the same `m=8` setup is:

```text
m,8,cosine,100000,1024,100000,42,1,16,32,8,64,1,32,41674,41.674000,25536.929716,3.915897530
```

So the 10 random rebuilds do not change the picture very much. The best run is a bit better than the single benchmark run, but only slightly. The average is also very close.

## Comparison With Larger `m`

Single-run benchmark rows for larger `m` values are:

```text
m,8,cosine,100000,1024,100000,42,1,16,32,8,64,1,32,41674,41.674000,25536.929716,3.915897530
m,12,cosine,100000,1024,100000,42,1,24,48,12,64,1,32,58868,58.868000,16827.641900,5.942603283
m,16,cosine,100000,1024,100000,42,1,32,64,16,64,1,32,71929,71.929000,12794.369418,7.815938147
```

The important point is:

```text
rebuilding m=8 many times gives about 40-42% recall
raising m to 12 gives about 59% recall
raising m to 16 gives about 72% recall
```

So if recall matters, changing `m` helps much more than rebuilding the same low-`m` index many times.

## Conclusion

This test suggests that index randomness does not strongly change the result when `m` is low. You may get a slightly better or slightly worse rebuild, but the overall recall stays in the same range.

Because of that, it is usually better to choose a larger `m` when building the index, instead of hoping that repeated rebuilds with different seeds will give a much better low-`m` graph.

In short:

```text
rebuilds change recall a little
larger m changes recall a lot
```
