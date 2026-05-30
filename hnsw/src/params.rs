#[derive(Clone, Copy)]
pub struct HnswParams {
    pub ef_construction: usize,
    pub def_neighbours: usize,
    pub max_neighbours: usize,
    pub max_neighbours_level0: usize,
    pub level_multiplier: f64,
    pub extend_candidates: bool,
    pub keep_pruned_connections: bool,
}
