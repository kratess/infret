use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;

use crate::{Distance, Hnsw, HnswEntry, HnswParams};

const DEFAULT_KMEANS_ITERATIONS: usize = 20;

#[derive(Clone)]
struct ClusterPayload<T> {
    global_id: usize,
    data: T,
}

#[derive(Clone, Debug)]
pub struct ClusteredSearchResult<T> {
    pub global_id: usize,
    pub distance: f32,
    pub data: T,
    pub cluster_id: usize,
}

#[derive(Clone, Debug)]
pub struct ClusteredSearchStats<T> {
    pub results: Vec<ClusteredSearchResult<T>>,
    pub ranked_clusters: Vec<(usize, f32)>,
    pub winner_cluster_id: Option<usize>,
    pub winner_cluster_rank: Option<usize>,
}

pub struct ClusteredHnsw<T> {
    dim: usize,
    distance: Distance,
    centroids: Vec<Vec<f32>>,
    clusters: Vec<Hnsw<ClusterPayload<T>>>,
}

impl<T> ClusteredHnsw<T>
where
    T: Clone + Send + Sync,
{
    pub fn build(
        dim: usize,
        distance: Distance,
        params: HnswParams,
        clusters_count: usize,
        entries: Vec<HnswEntry<T>>,
    ) -> Self {
        Self::build_with_seed(dim, distance, params, clusters_count, 42, entries)
    }

    pub fn build_with_seed(
        dim: usize,
        distance: Distance,
        params: HnswParams,
        clusters_count: usize,
        seed: u64,
        entries: Vec<HnswEntry<T>>,
    ) -> Self {
        assert!(dim > 0, "index dimension must be greater than zero");
        assert!(
            clusters_count > 0,
            "clusters_count must be greater than zero"
        );
        assert!(
            entries.len() >= clusters_count,
            "entries.len() must be at least clusters_count"
        );
        for entry in &entries {
            assert_eq!(
                entry.point.len(),
                dim,
                "vector dimension does not match index dimension"
            );
        }

        let points: Vec<Vec<f32>> = entries.iter().map(|entry| entry.point.clone()).collect();
        let assignments = kmeans_assignments(&points, clusters_count, distance, seed);
        let centroids = compute_centroids(&points, &assignments, clusters_count, dim);

        let mut grouped_entries = (0..clusters_count)
            .map(|_| Vec::<HnswEntry<ClusterPayload<T>>>::new())
            .collect::<Vec<_>>();

        for (global_id, (entry, cluster_id)) in entries.into_iter().zip(assignments).enumerate() {
            grouped_entries[cluster_id].push(HnswEntry {
                point: entry.point,
                data: ClusterPayload {
                    global_id,
                    data: entry.data,
                },
            });
        }

        let clusters = grouped_entries
            .into_iter()
            .enumerate()
            .map(|(cluster_id, cluster_entries)| {
                let mut index =
                    Hnsw::new_with_seed(dim, distance, params, 1, seed + cluster_id as u64);
                index.insert_batch(cluster_entries);
                index
            })
            .collect();

        Self {
            dim,
            distance,
            centroids,
            clusters,
        }
    }

    pub fn clusters_count(&self) -> usize {
        self.clusters.len()
    }

    pub fn centroids(&self) -> &[Vec<f32>] {
        &self.centroids
    }

    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<ClusteredSearchResult<T>> {
        self.search_with_stats(query, k, ef).results
    }

    pub fn search_with_stats(&self, query: &[f32], k: usize, ef: usize) -> ClusteredSearchStats<T> {
        self.search_top_clusters_with_stats(query, k, ef, self.clusters.len())
    }

    pub fn search_top_clusters(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        top_clusters: usize,
    ) -> Vec<ClusteredSearchResult<T>> {
        self.search_top_clusters_with_stats(query, k, ef, top_clusters)
            .results
    }

    pub fn search_top_clusters_batch<Q>(
        &self,
        queries: &[Q],
        k: usize,
        ef: usize,
        top_clusters: usize,
    ) -> Vec<Vec<ClusteredSearchResult<T>>>
    where
        Q: AsRef<[f32]> + Sync,
    {
        assert!(k > 0, "search k must be greater than zero");
        assert!(top_clusters > 0, "top_clusters must be greater than zero");
        for query in queries {
            assert_eq!(
                query.as_ref().len(),
                self.dim,
                "vector dimension does not match index dimension"
            );
        }

        queries
            .par_iter()
            .map(|query| self.search_top_clusters(query.as_ref(), k, ef, top_clusters))
            .collect()
    }

    pub fn search_top_clusters_batch_with_stats<Q>(
        &self,
        queries: &[Q],
        k: usize,
        ef: usize,
        top_clusters: usize,
    ) -> Vec<ClusteredSearchStats<T>>
    where
        Q: AsRef<[f32]> + Sync,
    {
        assert!(k > 0, "search k must be greater than zero");
        assert!(top_clusters > 0, "top_clusters must be greater than zero");
        for query in queries {
            assert_eq!(
                query.as_ref().len(),
                self.dim,
                "vector dimension does not match index dimension"
            );
        }

        queries
            .par_iter()
            .map(|query| self.search_top_clusters_with_stats(query.as_ref(), k, ef, top_clusters))
            .collect()
    }

    pub fn search_top_clusters_with_stats(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        top_clusters: usize,
    ) -> ClusteredSearchStats<T> {
        assert_eq!(
            query.len(),
            self.dim,
            "vector dimension does not match index dimension"
        );
        assert!(k > 0, "search k must be greater than zero");
        assert!(top_clusters > 0, "top_clusters must be greater than zero");

        let mut ranked_clusters: Vec<(usize, f32)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(cluster_id, centroid)| (cluster_id, self.distance.compute(query, centroid)))
            .collect();
        ranked_clusters.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let selected_clusters = top_clusters.min(self.clusters.len());
        let mut results: Vec<ClusteredSearchResult<T>> = ranked_clusters
            .iter()
            .take(selected_clusters)
            .flat_map(|(cluster_id, _)| {
                self.clusters[*cluster_id]
                    .search(query, k, ef)
                    .into_iter()
                    .map(|(_, distance, payload)| ClusteredSearchResult {
                        global_id: payload.global_id,
                        distance,
                        data: payload.data,
                        cluster_id: *cluster_id,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        results.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(k);

        let winner_cluster_id = results.first().map(|result| result.cluster_id);
        let winner_cluster_rank = winner_cluster_id.and_then(|cluster_id| {
            ranked_clusters
                .iter()
                .position(|(ranked_cluster_id, _)| *ranked_cluster_id == cluster_id)
                .map(|rank| rank + 1)
        });

        ClusteredSearchStats {
            results,
            ranked_clusters,
            winner_cluster_id,
            winner_cluster_rank,
        }
    }
}

fn kmeans_assignments(
    points: &[Vec<f32>],
    clusters_count: usize,
    distance: Distance,
    seed: u64,
) -> Vec<usize> {
    let dim = points[0].len();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut seeds: Vec<usize> = (0..points.len()).collect();
    seeds.shuffle(&mut rng);

    let mut centroids: Vec<Vec<f32>> = seeds
        .into_iter()
        .take(clusters_count)
        .map(|idx| points[idx].clone())
        .collect();
    let mut assignments = vec![0; points.len()];

    for _ in 0..DEFAULT_KMEANS_ITERATIONS {
        let mut changed = false;
        for (point_idx, point) in points.iter().enumerate() {
            let (best_cluster, _) = centroids
                .iter()
                .enumerate()
                .map(|(cluster_id, centroid)| (cluster_id, distance.compute(point, centroid)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .expect("centroids must be non-empty");

            if assignments[point_idx] != best_cluster {
                assignments[point_idx] = best_cluster;
                changed = true;
            }
        }

        rebalance_empty_clusters(points, &mut assignments, &centroids, distance);

        let next_centroids = compute_centroids(points, &assignments, clusters_count, dim);
        if !changed && next_centroids == centroids {
            break;
        }
        centroids = next_centroids;
    }

    assignments
}

fn rebalance_empty_clusters(
    points: &[Vec<f32>],
    assignments: &mut [usize],
    centroids: &[Vec<f32>],
    distance: Distance,
) {
    let mut counts = vec![0usize; centroids.len()];
    for &cluster_id in assignments.iter() {
        counts[cluster_id] += 1;
    }

    for empty_cluster_id in 0..centroids.len() {
        if counts[empty_cluster_id] > 0 {
            continue;
        }

        let candidate = assignments
            .iter()
            .enumerate()
            .filter(|(_, cluster_id)| counts[**cluster_id] > 1)
            .map(|(point_idx, cluster_id)| {
                (
                    point_idx,
                    *cluster_id,
                    distance.compute(&points[point_idx], &centroids[*cluster_id]),
                )
            })
            .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
            .expect("at least one cluster must contain more than one point");

        assignments[candidate.0] = empty_cluster_id;
        counts[candidate.1] -= 1;
        counts[empty_cluster_id] += 1;
    }
}

fn compute_centroids(
    points: &[Vec<f32>],
    assignments: &[usize],
    clusters_count: usize,
    dim: usize,
) -> Vec<Vec<f32>> {
    let mut sums = vec![vec![0.0; dim]; clusters_count];
    let mut counts = vec![0usize; clusters_count];

    for (point, &cluster_id) in points.iter().zip(assignments.iter()) {
        counts[cluster_id] += 1;
        for (sum, value) in sums[cluster_id].iter_mut().zip(point.iter()) {
            *sum += *value;
        }
    }

    for cluster_id in 0..clusters_count {
        assert!(
            counts[cluster_id] > 0,
            "kmeans produced an empty cluster; try a different seed or fewer clusters"
        );
        for value in &mut sums[cluster_id] {
            *value /= counts[cluster_id] as f32;
        }
        normalize_point(&mut sums[cluster_id]);
    }

    sums
}

fn normalize_point(point: &mut [f32]) {
    let norm = point.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in point {
            *value /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> HnswParams {
        HnswParams {
            ef_construction: 16,
            def_neighbours: 4,
            max_neighbours: 8,
            max_neighbours_level0: 16,
            level_multiplier: 1.0 / (4.0_f64).ln(),
            extend_candidates: false,
            keep_pruned_connections: false,
        }
    }

    fn dataset() -> Vec<HnswEntry<usize>> {
        vec![
            HnswEntry {
                point: vec![1.0, 0.0],
                data: 0,
            },
            HnswEntry {
                point: vec![0.98, 0.02],
                data: 1,
            },
            HnswEntry {
                point: vec![0.0, 1.0],
                data: 2,
            },
            HnswEntry {
                point: vec![0.02, 0.98],
                data: 3,
            },
        ]
    }

    #[test]
    fn fixed_seed_gives_same_centroids() {
        let index_a =
            ClusteredHnsw::build_with_seed(2, Distance::Euclidean, params(), 2, 7, dataset());
        let index_b =
            ClusteredHnsw::build_with_seed(2, Distance::Euclidean, params(), 2, 7, dataset());

        assert_eq!(index_a.centroids(), index_b.centroids());
    }

    #[test]
    fn search_returns_global_ids_and_winner_rank() {
        let index =
            ClusteredHnsw::build_with_seed(2, Distance::Euclidean, params(), 2, 7, dataset());

        let result = index.search_with_stats(&[1.0, 0.0], 1, 4);

        assert_eq!(result.results.len(), 1);
        assert_eq!(result.results[0].global_id, 0);
        assert_eq!(result.results[0].data, 0);
        assert_eq!(result.winner_cluster_rank, Some(1));
    }

    #[test]
    fn every_query_cluster_rank_is_consistent() {
        let index =
            ClusteredHnsw::build_with_seed(2, Distance::Euclidean, params(), 2, 7, dataset());

        let stats = index.search_with_stats(&[0.0, 1.0], 1, 4);
        let winner_cluster_id = stats.winner_cluster_id.expect("winner cluster");
        let winner_rank = stats.winner_cluster_rank.expect("winner rank");

        assert_eq!(stats.ranked_clusters[winner_rank - 1].0, winner_cluster_id);
    }
}
