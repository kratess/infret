use hnsw::{Distance, Hnsw, HnswEntry, HnswParams};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

fn random_points(size: usize, dim: usize, seed: Option<u64>) -> Vec<Vec<f32>> {
    let mut rng = match seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };
    let mut out = Vec::with_capacity(size);

    for _ in 0..size {
        let mut point: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();

        // Normalize for cosine similarity
        let norm = point.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm > 0.0 {
            for x in &mut point {
                *x /= norm;
            }
        }

        out.push(point);
    }

    out
}

fn benchmark_recall_and_rps(
    hnsw: &Hnsw<usize>,
    queries: &[(Vec<f32>, usize)],
    exact_searches: usize,
    ef: usize,
) -> (usize, f64, f64, f64) {
    let t_search = std::time::Instant::now();
    let total_queries = queries.len().min(exact_searches);

    let success: usize = queries
        .par_iter()
        .take(total_queries)
        .map(|(point, id)| {
            let results = hnsw.search(point, 1, ef);
            usize::from(results.len() > 0 && results[0].2 == *id)
        })
        .sum();

    let elapsed = t_search.elapsed().as_secs_f64();
    let recall = if total_queries == 0 {
        0.0
    } else {
        success as f64 * 100.0 / total_queries as f64
    };
    let requests_per_second = if elapsed == 0.0 {
        0.0
    } else {
        total_queries as f64 / elapsed
    };

    (success, recall, requests_per_second, elapsed)
}

fn main() {
    const DATASET_SIZE: usize = 10_000;
    const DIM: usize = 512;
    const EXACT_SEARCHES: usize = 10_000;
    const SEGMENTS_COUNT: usize = 1;
    const SEED: u64 = 42;
    const M: usize = 16;
    const EF_VALUES: [usize; 1] = [32]; // 15.43s 15.60s 15.34s 16.10s 16.12s

    let layer_params = HnswParams {
        max_neighbours: M,
        max_neighbours_level0: 2 * M,
        def_neighbours: M,
        ef_construction: 64,
        level_multiplier: 1.0,
        extend_candidates: false,
        keep_pruned_connections: false,
    };

    let mut hnsw = Hnsw::<usize>::new_with_seed(
        DIM,
        Distance::CosineSimilarity,
        layer_params,
        SEGMENTS_COUNT,
        SEED,
    );
    let dataset: Vec<HnswEntry<usize>> = random_points(DATASET_SIZE, DIM, Some(SEED))
        .par_iter()
        .enumerate()
        .map(|(i, point)| HnswEntry {
            point: point.clone(),
            data: i,
        })
        .collect();
    let benchmark_queries: Vec<(Vec<f32>, usize)> = dataset
        .iter()
        .map(|entry| (entry.point.clone(), entry.data))
        .collect();

    let t_insert = std::time::Instant::now();
    println!("Starting insert batch with benchmark seed {SEED}");
    hnsw.insert_batch(dataset);
    println!("insert: {:.2}s", t_insert.elapsed().as_secs_f64());

    println!("ef,success,recall_percent,qps,time_seconds");
    for ef in EF_VALUES {
        let (success, recall, requests_per_second, elapsed) =
            benchmark_recall_and_rps(&hnsw, &benchmark_queries, EXACT_SEARCHES, ef);

        println!("{ef},{success},{recall:.4},{requests_per_second:.4},{elapsed:.4}");
    }
}
