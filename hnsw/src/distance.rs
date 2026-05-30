use simsimd::SpatialSimilarity;

#[derive(Clone, Copy)]
pub enum Distance {
    CosineSimilarity,
    DotProduct,
    Euclidean,
    Manhattan,
}

impl Distance {
    pub fn compute(&self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Distance::CosineSimilarity => f32::cosine(a, b).unwrap() as f32, // range [0, 2]
            Distance::DotProduct => 1.0 - f32::dot(a, b).unwrap() as f32, // normalized vectors range [0, 2]
            Distance::Euclidean => f32::euclidean(a, b).unwrap() as f32, // normalized vectors range [0, 2]
            Distance::Manhattan => a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum(), // normalized vectors range [0, 2*sqrt(dim)]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_approx_eq(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    #[test]
    fn cosine_similarity_is_zero_for_equal_unit_vectors() {
        assert_approx_eq(
            Distance::CosineSimilarity.compute(&[1.0, 0.0], &[1.0, 0.0]),
            0.0,
        );
    }

    #[test]
    fn dot_product_distance_orders_normalized_vectors() {
        assert_approx_eq(Distance::DotProduct.compute(&[1.0, 0.0], &[1.0, 0.0]), 0.0);
        assert_approx_eq(Distance::DotProduct.compute(&[1.0, 0.0], &[0.0, 1.0]), 1.0);
    }

    #[test]
    fn euclidean_distance_uses_vector_magnitude() {
        assert_approx_eq(Distance::Euclidean.compute(&[0.0, 0.0], &[3.0, 4.0]), 5.0);
    }

    #[test]
    fn manhattan_distance_sums_component_differences() {
        assert_approx_eq(Distance::Manhattan.compute(&[1.0, -2.0], &[-1.0, 3.0]), 7.0);
    }
}
