use std::collections::{BinaryHeap, HashSet};

use crossbeam_utils::CachePadded;
use rand::{Rng, SeedableRng, distributions::Open01, rngs::StdRng};
use rayon::prelude::*;

use crate::{
    distance::Distance,
    entry::HnswEntry,
    heap::{MaxHeapEntry, MinHeapEntry},
    params::HnswParams,
    search_scratch::SearchScratch,
};

pub struct Hnsw<T> {
    dim: usize,
    segments: Vec<CachePadded<HnswSegment<T>>>,
}

impl<T> Hnsw<T>
where
    T: Clone + Send + Sync,
{
    pub fn new(dim: usize, distance: Distance, params: HnswParams, segments_count: usize) -> Self {
        Self::assert_valid_configuration(dim, params, segments_count);

        Hnsw {
            dim,
            segments: (0..segments_count)
                .map(|_| CachePadded::new(HnswSegment::new(distance, params)))
                .collect(),
        }
    }

    pub fn new_with_seed(
        dim: usize,
        distance: Distance,
        params: HnswParams,
        segments_count: usize,
        seed: u64,
    ) -> Self {
        Self::assert_valid_configuration(dim, params, segments_count);

        Hnsw {
            dim,
            segments: (0..segments_count)
                .map(|segment_idx| {
                    CachePadded::new(HnswSegment::new_with_seed(
                        distance,
                        params,
                        seed.wrapping_add(segment_idx as u64),
                    ))
                })
                .collect(),
        }
    }

    pub fn insert(&mut self, entry: HnswEntry<T>) {
        self.assert_valid_point(&entry.point);

        let segment = self
            .segments
            .iter_mut()
            .min_by_key(|segment| segment.points.len())
            .expect("Hnsw must contain at least one segment");

        segment.insert(entry);
    }

    pub fn insert_batch(&mut self, entries: Vec<HnswEntry<T>>) {
        for entry in &entries {
            self.assert_valid_point(&entry.point);
        }

        let batch_len = entries.len();
        let segments_len = self.segments.len();

        let chunk_size = batch_len.div_ceil(segments_len).max(1);

        self.segments
            .par_iter_mut()
            .zip(entries.into_par_iter().chunks(chunk_size))
            .for_each(|(segment, chunk_entries)| {
                segment.insert_batch(chunk_entries);
            });
    }

    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(usize, f32, T)> {
        self.assert_valid_search(query, k);
        self.search_validated(query, k, ef)
    }

    fn search_validated(&self, query: &[f32], k: usize, ef: usize) -> Vec<(usize, f32, T)> {
        let ef = ef.max(k);

        let mut results: Vec<(usize, f32, T)> = self
            .segments
            .par_iter()
            .flat_map(|segment| {
                segment
                    .k_nn_search(query, k, ef)
                    .into_iter()
                    .map(|(idx, dist)| (idx, dist, segment.payload[idx].clone()))
                    .collect::<Vec<_>>()
            })
            .collect();

        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        results.truncate(k);

        results
    }

    pub fn search_batch<Q>(&self, queries: &[Q], k: usize, ef: usize) -> Vec<Vec<(usize, f32, T)>>
    where
        Q: AsRef<[f32]> + Sync,
    {
        assert!(k > 0, "search k must be greater than zero");
        for query in queries {
            self.assert_valid_point(query.as_ref());
        }

        queries
            .par_iter()
            .map(|query| self.search_validated(query.as_ref(), k, ef))
            .collect()
    }

    fn assert_valid_configuration(dim: usize, params: HnswParams, segments_count: usize) {
        assert!(dim > 0, "index dimension must be greater than zero");
        assert!(
            segments_count > 0,
            "segments_count must be greater than zero"
        );
        assert!(
            params.max_neighbours > 0,
            "max_neighbours must be greater than zero"
        );
        assert!(
            params.max_neighbours_level0 >= params.max_neighbours,
            "max_neighbours_level0 must be at least max_neighbours"
        );
        assert!(
            params.def_neighbours > 0 && params.def_neighbours <= params.max_neighbours,
            "def_neighbours must be between 1 and max_neighbours"
        );
        assert!(
            params.ef_construction >= params.def_neighbours,
            "ef_construction must be at least def_neighbours"
        );
        assert!(
            params.level_multiplier.is_finite() && params.level_multiplier >= 0.0,
            "level_multiplier must be finite and non-negative"
        );
    }

    #[inline]
    fn assert_valid_point(&self, point: &[f32]) {
        assert_eq!(
            point.len(),
            self.dim,
            "vector dimension does not match index dimension"
        );
    }

    #[inline]
    fn assert_valid_search(&self, query: &[f32], k: usize) {
        self.assert_valid_point(query);
        assert!(k > 0, "search k must be greater than zero");
    }
}

struct HnswSegment<T> {
    distance: Distance,
    params: HnswParams,

    points: Vec<Vec<f32>>,
    edges: Vec<Vec<Vec<usize>>>,
    root: Option<(usize, u8)>,
    payload: Vec<T>,

    max_layer: u8,
    rng: StdRng,
}

impl<T> HnswSegment<T> {
    fn new(distance: Distance, params: HnswParams) -> Self {
        HnswSegment {
            distance,
            params,
            points: Vec::new(),
            edges: Vec::new(),
            root: None,
            payload: Vec::new(),
            max_layer: u8::MAX,
            rng: StdRng::from_entropy(),
        }
    }

    fn new_with_seed(distance: Distance, params: HnswParams, seed: u64) -> Self {
        HnswSegment {
            distance,
            params,
            points: Vec::new(),
            edges: Vec::new(),
            root: None,
            payload: Vec::new(),
            max_layer: u8::MAX,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    #[inline(always)]
    fn point(&self, node: usize) -> &[f32] {
        &self.points[node]
    }

    fn push_point(&mut self, entry: HnswEntry<T>, max_layer: u8) -> usize {
        let node = self.points.len();

        self.points.push(entry.point);
        self.payload.push(entry.data);

        self.edges
            .push(vec![Vec::<usize>::new(); max_layer as usize + 1]);
        node
    }

    fn push_points(&mut self, entries: Vec<HnswEntry<T>>, max_layers: &[u8]) -> usize {
        let base_idx = self.points.len();
        let len = entries.len();

        self.points.reserve(len);
        self.payload.reserve(len);
        self.edges.reserve(len);

        for entry in entries {
            self.points.push(entry.point);
            self.payload.push(entry.data);
        }

        self.edges.extend(
            max_layers
                .iter()
                .map(|&max_layer| vec![Vec::<usize>::new(); max_layer as usize + 1]),
        );

        base_idx
    }

    /*
    INSERT(hnsw, q, M, Mmax, efConstruction, mL)
    Input: multilayer graph hnsw, new element q, number of established
    connections M, maximum number of connections for each element
    per layer Mmax, size of the dynamic candidate list efConstruction, normalization factor for level generation mL
    Output: update hnsw inserting element q
    1 W ← ∅ // list for the currently found nearest elements
    2 ep ← get enter point for hnsw
    3 L ← level of ep // top layer for hnsw
    4 l ← ⌊-ln(unif(0..1))∙mL⌋ // new element’s level
    5 for lc ← L … l+1
    6 W ← SEARCH-LAYER(q, ep, ef=1, lc)
    7 ep ← get the nearest element from W to q
    8 for lc ← min(L, l) … 0
    9 W ← SEARCH-LAYER(q, ep, efConstruction, lc)
    10 neighbors ← SELECT-NEIGHBORS(q, W, M, lc) // alg. 3 or alg. 4
    11 add bidirectionall connectionts from neighbors to q at layer lc
    12 for each e ∈ neighbors // shrink connections if needed
    13 eConn ← neighbourhood(e) at layer lc
    14 if │eConn│ > Mmax // shrink connections of e
    // if lc = 0 then Mmax = Mmax0
    15 eNewConn ← SELECT-NEIGHBORS(e, eConn, Mmax, lc)
    // alg. 3 or alg. 4
    16 set neighbourhood(e) at layer lc to eNewConn
    17 ep ← W
    18 if l > L
    19 set enter point for hnsw to q
    */
    fn insert(&mut self, entry: HnswEntry<T>) {
        let max_layer = self.calculate_layer();

        let node = self.push_point(entry, max_layer);

        let mut scratch = SearchScratch::new(self.points.len());

        self.insert_node(&mut scratch, node, max_layer);
    }

    fn insert_batch(&mut self, entries: Vec<HnswEntry<T>>) {
        let batch_len = entries.len();
        if batch_len == 0 {
            return;
        }

        let max_layers: Vec<u8> = std::iter::repeat_with(|| self.calculate_layer())
            .take(batch_len)
            .collect();

        let base_index = self.push_points(entries, &max_layers);

        let mut scratch = SearchScratch::new(self.points.len());

        for (i, &max_layer) in max_layers.iter().enumerate() {
            self.insert_node(&mut scratch, base_index + i, max_layer);
        }
    }

    fn insert_node(&mut self, scratch: &mut SearchScratch, node: usize, max_layer: u8) {
        let Some((root_node, root_layer)) = self.root else {
            self.root = Some((node, max_layer));
            return;
        };
        let mut entry_points = vec![root_node];

        // compute search in layers greater than insert layer allocation
        for layer in ((max_layer + 1)..=root_layer).rev() {
            if let Some(ep) = self
                .search_layer(scratch, self.point(node), &entry_points, 1, layer)
                .first()
            {
                entry_points[0] = ep.0;
            }
        }

        // compute layers where both max layer and root are present
        for layer in (0..=max_layer.min(root_layer)).rev() {
            let HnswParams {
                def_neighbours,
                max_neighbours,
                max_neighbours_level0,
                ef_construction,
                extend_candidates,
                keep_pruned_connections,
                ..
            } = self.params;
            let layer_max_neighbours = if layer == 0 {
                max_neighbours_level0
            } else {
                max_neighbours
            };

            let candidate_neighbours = self.search_layer(
                scratch,
                self.point(node),
                &entry_points,
                ef_construction,
                layer,
            );
            let selected_neighbors = self.select_neighbours_heuristic(
                Some(node),
                self.point(node),
                &candidate_neighbours,
                def_neighbours,
                layer,
                extend_candidates,
                keep_pruned_connections,
                true,
            );
            selected_neighbors.iter().for_each(|neighbour| {
                self.create_bidirectional_connection(node, neighbour.0, layer)
            });

            // shrink connections if needed
            for neighbour in selected_neighbors {
                let neighbour_connections = self.neighbors(neighbour.0, layer);
                // shrink connections of e
                if neighbour_connections.len() > layer_max_neighbours {
                    let neighbour_connections_with_dist: Vec<(usize, f32)> = neighbour_connections
                        .iter()
                        .map(|&n| {
                            (
                                n,
                                self.distance
                                    .compute(self.point(neighbour.0), self.point(n)),
                            )
                        })
                        .collect();

                    let neighbour_new_connections = self.select_neighbours_heuristic(
                        Some(neighbour.0),
                        self.point(neighbour.0),
                        &neighbour_connections_with_dist,
                        layer_max_neighbours,
                        layer,
                        extend_candidates,
                        keep_pruned_connections,
                        false,
                    );

                    self.set_bidirectional_neighbourhood(
                        neighbour.0,
                        &neighbour_new_connections
                            .iter()
                            .map(|n| n.0)
                            .collect::<Vec<usize>>(),
                        layer,
                    );
                }
            }

            entry_points = candidate_neighbours
                .iter()
                .map(|n| n.0)
                .collect::<Vec<usize>>();
        }

        if max_layer > root_layer {
            self.root = Some((node, max_layer));
        }
    }

    fn neighbors(&self, node: usize, layer: u8) -> &[usize] {
        return &self.edges[node][layer as usize];
    }

    fn create_bidirectional_connection(&mut self, node1: usize, node2: usize, layer: u8) {
        let layer = layer as usize;

        if node1 >= self.edges.len() || node2 >= self.edges.len() {
            return;
        }

        if layer >= self.edges[node1].len() || layer >= self.edges[node2].len() {
            return;
        }

        if !self.edges[node1][layer].contains(&node2) {
            self.edges[node1][layer].push(node2);
        }

        if !self.edges[node2][layer].contains(&node1) {
            self.edges[node2][layer].push(node1);
        }
    }

    fn set_bidirectional_neighbourhood(
        &mut self,
        node: usize,
        new_connections: &[usize],
        layer: u8,
    ) {
        let layer = layer as usize;

        if node >= self.edges.len() {
            return;
        }

        if layer >= self.edges[node].len() {
            return;
        }

        let previous_connections = self.edges[node][layer].clone();

        for previous in previous_connections {
            if !new_connections.contains(&previous) && layer < self.edges[previous].len() {
                self.edges[previous][layer].retain(|&neighbor| neighbor != node);
            }
        }

        self.edges[node][layer] = new_connections.to_vec();

        for &new_connection in new_connections {
            if layer < self.edges[new_connection].len()
                && !self.edges[new_connection][layer].contains(&node)
            {
                self.edges[new_connection][layer].push(node);
            }
        }
    }

    fn calculate_layer(&mut self) -> u8 {
        let level_multiplier = self.params.level_multiplier;

        loop {
            let u: f64 = self.rng.sample(Open01);
            let result = (-u.ln() * level_multiplier).floor() as u8;

            if result <= self.max_layer {
                return result;
            }
        }
    }

    /*
    SEARCH-LAYER(q, ep, ef, lc)
    Input: query element q, enter points ep, number of nearest to q elements to return ef, layer number lc
    Output: ef closest neighbors to q
    1 v ← ep // set of visited elements
    2 C ← ep // set of candidates
    3 W ← ep // dynamic list of found nearest neighbors
    4 while │C│ > 0
    5 c ← extract nearest element from C to q
    6 f ← get furthest element from W to q
    7 if distance(c, q) > distance(f, q)
    8 break // all elements in W are evaluated
    9 for each e ∈ neighbourhood(c) at layer lc // update C and W
    10 if e ∉ v
    11 v ← v ⋃ e
    12 f ← get furthest element from W to q
    13 if distance(e, q) < distance(f, q) or │W│ < ef
    14 C ← C ⋃ e
    15 W ← W ⋃ e
    16 if │W│ > ef
    17 remove furthest element from W to q
    18 return W
    */
    // Returns already sorted
    fn search_layer(
        &self,
        scratch: &mut SearchScratch,
        query: &[f32],
        entry_points: &[usize],
        ef: usize,
        layer: u8,
    ) -> Vec<(usize, f32)> {
        scratch.next();

        //let mut visited = HashSet::new();
        let mut candidates: BinaryHeap<MinHeapEntry> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxHeapEntry> = BinaryHeap::new();

        for &entry_point in entry_points {
            if !scratch.visit(entry_point) {
                continue;
            }

            let entry_distance = self.distance.compute(query, self.point(entry_point));

            candidates.push(MinHeapEntry {
                idx: entry_point,
                dist: entry_distance,
            });

            results.push(MaxHeapEntry {
                idx: entry_point,
                dist: entry_distance,
            });

            if results.len() > ef {
                results.pop();
            }
        }

        while let Some(candidate) = candidates.pop() {
            let worst = results.peek().unwrap();

            if candidate.dist > worst.dist {
                break;
            }

            for &neighbor_index in self.neighbors(candidate.idx, layer) {
                if !scratch.visit(neighbor_index) {
                    continue;
                }

                let distance = self.distance.compute(query, self.point(neighbor_index));

                if results.len() < ef || distance < results.peek().unwrap().dist {
                    candidates.push(MinHeapEntry {
                        idx: neighbor_index,
                        dist: distance,
                    });

                    results.push(MaxHeapEntry {
                        idx: neighbor_index,
                        dist: distance,
                    });

                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut results_vec: Vec<(usize, f32)> = results
            .into_iter()
            .map(|entry| (entry.idx, entry.dist))
            .collect();

        results_vec.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        results_vec
    }

    /*
    SELECT-NEIGHBORS-SIMPLE(q, C, M)
    Input: base element q, candidate elements C, number of neighbors to
    return M
    Output: M nearest elements to q
    return M nearest elements from C to q
    */
    #[allow(unused)]
    fn select_neighbours_simple(
        &self,
        _query: &[f32],
        candidates: &[(usize, f32)],
        max_count: usize,
    ) -> Vec<(usize, f32)> {
        let limit = candidates.len().min(max_count);
        if limit == 0 {
            return Vec::new();
        }

        candidates[..limit].to_vec()
    }

    /*
    Algorithm 4
    SELECT-NEIGHBORS-HEURISTIC(q, C, M, lc, extendCandidates, keepPrunedConnections)
    Input: base element q, candidate elements C, number of neighbors to
    return M, layer number lc, flag indicating whether or not to extend
    candidate list extendCandidates, flag indicating whether or not to add
    discarded elements keepPrunedConnections
    Output: M elements selected by the heuristic
    1 R ← ∅
    2 W ← C // working queue for the candidates
    3 if extendCandidates // extend candidates by their neighbors
    4 for each e ∈ C
    5 for each eadj ∈ neighbourhood(e) at layer lc
    6 if eadj ∉ W
    7 W ← W ⋃ eadj
    8 Wd ← ∅ // queue for the discarded candidates
    9 while │W│ > 0 and │R│< M
    10 e ← extract nearest element from W to q
    11 if e is closer to q compared to any element from R
    12 R ← R ⋃ e
    13 else
    14 Wd ← Wd ⋃ e
    15 if keepPrunedConnections // add some of the discarded
    // connections from Wd
    16 while │Wd│> 0 and │R│< M
    17 R ← R ⋃ extract nearest element from Wd to q
    18 return R
    */
    fn select_neighbours_heuristic(
        &self,
        base_node: Option<usize>,
        query: &[f32],
        candidates: &[(usize, f32)],
        max_count: usize,
        layer: u8,
        extend_candidates: bool,
        keep_pruned_connections: bool,
        candidates_are_sorted_unique: bool,
    ) -> Vec<(usize, f32)> {
        if max_count == 0 || candidates.is_empty() {
            return Vec::new();
        }

        if !extend_candidates && candidates_are_sorted_unique {
            return self.select_from_sorted_candidates(
                base_node,
                candidates,
                max_count,
                keep_pruned_connections,
            );
        }

        let mut seen = HashSet::new();
        let mut working: Vec<(usize, f32)> = Vec::new();

        for &(idx, dist) in candidates {
            if Some(idx) != base_node && seen.insert(idx) {
                working.push((idx, dist));
            }
        }

        if extend_candidates {
            let seeds: Vec<usize> = working.iter().map(|(idx, _)| *idx).collect();
            for idx in seeds {
                for &adj in self.neighbors(idx, layer) {
                    if Some(adj) != base_node && seen.insert(adj) {
                        working.push((adj, self.distance.compute(query, self.point(adj))));
                    }
                }
            }
        }

        working.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut selected = Vec::with_capacity(max_count.min(working.len()));
        let mut pruned = Vec::new();

        for candidate in working {
            if selected.len() >= max_count {
                break;
            }

            let is_closer_to_query_than_selected = selected.iter().all(|(selected_idx, _)| {
                self.distance
                    .compute(self.point(candidate.0), self.point(*selected_idx))
                    > candidate.1
            });

            if is_closer_to_query_than_selected {
                selected.push(candidate);
            } else {
                pruned.push(candidate);
            }
        }

        if keep_pruned_connections && selected.len() < max_count {
            for candidate in pruned {
                if selected.len() >= max_count {
                    break;
                }
                selected.push(candidate);
            }
        }

        selected
    }

    fn select_from_sorted_candidates(
        &self,
        base_node: Option<usize>,
        candidates: &[(usize, f32)],
        max_count: usize,
        keep_pruned_connections: bool,
    ) -> Vec<(usize, f32)> {
        let mut selected = Vec::with_capacity(max_count.min(candidates.len()));
        let mut pruned = Vec::new();

        for &candidate in candidates {
            if selected.len() >= max_count {
                break;
            }
            if Some(candidate.0) == base_node {
                continue;
            }

            let is_closer_to_query_than_selected = selected.iter().all(|(selected_idx, _)| {
                self.distance
                    .compute(self.point(candidate.0), self.point(*selected_idx))
                    > candidate.1
            });

            if is_closer_to_query_than_selected {
                selected.push(candidate);
            } else if keep_pruned_connections {
                pruned.push(candidate);
            }
        }

        if keep_pruned_connections && selected.len() < max_count {
            selected.extend(pruned.into_iter().take(max_count - selected.len()));
        }

        selected
    }

    /*
    Algorithm 5
    K-NN-SEARCH(hnsw, q, K, ef)
    Input: multilayer graph hnsw, query element q, number of nearest
    neighbors to return K, size of the dynamic candidate list ef
    Output: K nearest elements to q
    1 W ← ∅ // set for the current nearest elements
    2 ep ← get enter point for hnsw
    3 L ← level of ep // top layer for hnsw
    4 for lc ← L … 1
    5 W ← SEARCH-LAYER(q, ep, ef=1, lc)
    6 ep ← get nearest element from W to q
    7 W ← SEARCH-LAYER(q, ep, ef, lc =0)
    8 return K nearest elements from W to q
    */
    fn k_nn_search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(usize, f32)> {
        let Some((mut ep, root_layer)) = self.root else {
            return Vec::new();
        };

        let mut scratch = SearchScratch::new(self.points.len());

        for layer in (1..=root_layer).rev() {
            let w = self.search_layer(&mut scratch, query, &[ep], 1, layer);

            if let Some(&(nearest_idx, _)) = w.first() {
                ep = nearest_idx;
            }
        }

        let mut w = self.search_layer(&mut scratch, query, &[ep], ef, 0);
        w.truncate(k);
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> HnswParams {
        HnswParams {
            ef_construction: 64,
            def_neighbours: 8,
            max_neighbours: 16,
            max_neighbours_level0: 32,
            level_multiplier: 1.0 / (16_f64).ln(),
            extend_candidates: false,
            keep_pruned_connections: false,
        }
    }

    #[test]
    #[should_panic(expected = "index dimension must be greater than zero")]
    fn rejects_zero_dimension() {
        let _ = Hnsw::<usize>::new(0, Distance::Euclidean, params(), 1);
    }

    #[test]
    #[should_panic(expected = "segments_count must be greater than zero")]
    fn rejects_zero_segments() {
        let _ = Hnsw::<usize>::new(2, Distance::Euclidean, params(), 0);
    }

    #[test]
    #[should_panic(expected = "vector dimension does not match index dimension")]
    fn rejects_insert_with_wrong_dimension() {
        let mut index = Hnsw::<usize>::new(2, Distance::Euclidean, params(), 1);
        index.insert(HnswEntry {
            point: vec![1.0],
            data: 1,
        });
    }

    #[test]
    #[should_panic(expected = "vector dimension does not match index dimension")]
    fn rejects_batch_insert_with_wrong_dimension() {
        let mut index = Hnsw::<usize>::new(2, Distance::Euclidean, params(), 1);
        index.insert_batch(vec![
            HnswEntry {
                point: vec![1.0, 0.0],
                data: 1,
            },
            HnswEntry {
                point: vec![1.0],
                data: 2,
            },
        ]);
    }

    #[test]
    #[should_panic(expected = "vector dimension does not match index dimension")]
    fn rejects_search_with_wrong_dimension() {
        let index = Hnsw::<usize>::new(2, Distance::Euclidean, params(), 1);
        let _ = index.search(&[1.0], 1, 8);
    }

    #[test]
    #[should_panic(expected = "search k must be greater than zero")]
    fn rejects_zero_search_count() {
        let index = Hnsw::<usize>::new(2, Distance::Euclidean, params(), 1);
        let _ = index.search(&[1.0, 0.0], 0, 8);
    }
}
