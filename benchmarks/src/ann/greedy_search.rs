use std::{cmp::Ordering, collections::BinaryHeap, time::Instant};

use hnsw::Distance;

#[derive(Clone, Copy)]
struct Candidate {
    id: usize,
    distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

pub struct SearchMeasurement {
    pub success: usize,
    pub recall_percent: f64,
    pub qps: f64,
    pub elapsed_seconds: f64,
}

pub fn measure(
    points: &[Vec<f32>],
    query_count: usize,
    k: usize,
    distance: Distance,
) -> SearchMeasurement {
    let start = Instant::now();
    let results: Vec<Vec<usize>> = points
        .iter()
        .take(query_count)
        .map(|query| nearest_ids(points, query, k, distance))
        .collect();
    let elapsed_seconds = start.elapsed().as_secs_f64();

    let success = results
        .iter()
        .enumerate()
        .filter(|(expected_id, result)| result.contains(expected_id))
        .count();
    SearchMeasurement {
        success,
        recall_percent: success as f64 * 100.0 / query_count as f64,
        qps: query_count as f64 / elapsed_seconds,
        elapsed_seconds,
    }
}

fn nearest_ids(points: &[Vec<f32>], query: &[f32], k: usize, distance: Distance) -> Vec<usize> {
    let mut nearest = BinaryHeap::with_capacity(k + 1);

    for (id, point) in points.iter().enumerate() {
        let score = distance.compute(query, point);
        nearest.push(Candidate {
            id,
            distance: score,
        });
        if nearest.len() > k {
            nearest.pop();
        }
    }

    nearest.into_iter().map(|candidate| candidate.id).collect()
}
