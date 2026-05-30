use rand::{Rng, SeedableRng, rngs::StdRng};

pub fn normalized_points(size: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    assert!(dim > 0, "dataset dimension must be greater than zero");

    let mut rng = StdRng::seed_from_u64(seed);
    let mut points = Vec::with_capacity(size);

    for _ in 0..size {
        let mut point: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0_f32..1.0_f32)).collect();
        let norm = point.iter().map(|value| value * value).sum::<f32>().sqrt();
        if norm > 0.0 {
            for value in &mut point {
                *value /= norm;
            }
        }
        points.push(point);
    }
    points
}

#[cfg(test)]
mod tests {
    use super::normalized_points;

    #[test]
    fn same_seed_generates_same_dataset() {
        assert_eq!(normalized_points(10, 4, 42), normalized_points(10, 4, 42));
    }

    #[test]
    fn larger_dataset_keeps_the_same_seeded_prefix() {
        assert_eq!(
            normalized_points(5, 4, 42),
            normalized_points(10, 4, 42)[..5]
        );
    }
}
