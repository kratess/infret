pub struct SearchScratch {
    visited: Vec<usize>,
    visit_id: usize,
}

impl SearchScratch {
    pub fn new(size: usize) -> Self {
        Self {
            visited: vec![0; size],
            visit_id: 0,
        }
    }

    #[inline(always)]
    pub fn resize(&mut self, size: usize) {
        if self.visited.len() < size {
            self.visited.resize(size, 0);
        }
    }

    #[inline(always)]
    pub fn next(&mut self) {
        self.visit_id = self.visit_id.wrapping_add(1);

        if self.visit_id == 0 {
            self.visited.fill(0);
            self.visit_id = 1;
        }
    }

    #[inline(always)]
    pub fn visit(&mut self, idx: usize) -> bool {
        if self.visited[idx] == self.visit_id {
            false
        } else {
            self.visited[idx] = self.visit_id;
            true
        }
    }

    #[inline(always)]
    pub fn is_visited(&self, idx: usize) -> bool {
        self.visited[idx] == self.visit_id
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.visited.fill(0);
        self.visit_id = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_visits_within_a_search_generation() {
        let mut scratch = SearchScratch::new(2);
        scratch.next();

        assert!(scratch.visit(1));
        assert!(scratch.is_visited(1));
        assert!(!scratch.visit(1));
    }

    #[test]
    fn next_allows_nodes_to_be_visited_again() {
        let mut scratch = SearchScratch::new(1);
        scratch.next();
        assert!(scratch.visit(0));

        scratch.next();

        assert!(!scratch.is_visited(0));
        assert!(scratch.visit(0));
    }

    #[test]
    fn resize_extends_visit_capacity_without_resetting_generation() {
        let mut scratch = SearchScratch::new(1);
        scratch.next();
        assert!(scratch.visit(0));

        scratch.resize(3);

        assert!(scratch.is_visited(0));
        assert!(scratch.visit(2));
    }

    #[test]
    fn clear_resets_recorded_visits() {
        let mut scratch = SearchScratch::new(1);
        scratch.next();
        assert!(scratch.visit(0));

        scratch.clear();
        scratch.next();

        assert!(!scratch.is_visited(0));
        assert!(scratch.visit(0));
    }

    #[test]
    fn generation_wrap_clears_stale_markers() {
        let mut scratch = SearchScratch::new(1);
        scratch.visit_id = usize::MAX;
        scratch.visited[0] = 1;

        scratch.next();

        assert_eq!(scratch.visit_id, 1);
        assert!(!scratch.is_visited(0));
        assert!(scratch.visit(0));
    }
}
