#[derive(Debug, Clone, Copy)]
pub struct MinHeapEntry {
    pub idx: usize,
    pub dist: f32,
}
impl PartialEq for MinHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for MinHeapEntry {}
impl PartialOrd for MinHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        other.dist.partial_cmp(&self.dist)
    }
}
impl Ord for MinHeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxHeapEntry {
    pub idx: usize,
    pub dist: f32,
}
impl PartialEq for MaxHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for MaxHeapEntry {}
impl PartialOrd for MaxHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.dist.partial_cmp(&other.dist)
    }
}
impl Ord for MaxHeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BinaryHeap;

    use super::*;

    #[test]
    fn min_heap_entry_pops_nearest_distance_first() {
        let mut heap = BinaryHeap::new();
        heap.push(MinHeapEntry { idx: 1, dist: 2.0 });
        heap.push(MinHeapEntry { idx: 2, dist: 0.5 });
        heap.push(MinHeapEntry { idx: 3, dist: 1.0 });

        assert_eq!(heap.pop().unwrap().idx, 2);
        assert_eq!(heap.pop().unwrap().idx, 3);
        assert_eq!(heap.pop().unwrap().idx, 1);
    }

    #[test]
    fn max_heap_entry_pops_furthest_distance_first() {
        let mut heap = BinaryHeap::new();
        heap.push(MaxHeapEntry { idx: 1, dist: 2.0 });
        heap.push(MaxHeapEntry { idx: 2, dist: 0.5 });
        heap.push(MaxHeapEntry { idx: 3, dist: 1.0 });

        assert_eq!(heap.pop().unwrap().idx, 1);
        assert_eq!(heap.pop().unwrap().idx, 3);
        assert_eq!(heap.pop().unwrap().idx, 2);
    }
}
