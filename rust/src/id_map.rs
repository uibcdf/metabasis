//! Public state IDs map to stable positions, independently of discovery order.

use std::collections::HashMap;

// A Vec cannot have a valid element at this position.
const EMPTY: usize = usize::MAX;

#[derive(Clone, Default)]
pub struct IdMap {
    dense: Vec<usize>,
    sparse: HashMap<i64, usize>,
    retry_at: usize,
}

impl IdMap {
    #[inline]
    pub fn get(&self, id: &i64) -> Option<&usize> {
        if (*id as u64) < self.dense.len() as u64 {
            let slot = &self.dense[*id as usize];
            (*slot != EMPTY).then_some(slot)
        } else {
            self.sparse.get(id)
        }
    }

    pub fn contains_key(&self, id: &i64) -> bool {
        self.get(id).is_some()
    }

    /// Return the existing position or assign the next position in the node vector.
    #[inline]
    pub fn get_or_insert(&mut self, id: i64, next: usize) -> usize {
        let key = id as u64;
        if key >= self.dense.len() as u64 && key < 2 * (next as u64 + 1) && next >= self.retry_at {
            self.try_grow(key as usize + 1, next);
        }
        if key < self.dense.len() as u64 {
            let slot = &mut self.dense[key as usize];
            if *slot == EMPTY {
                *slot = next;
            }
            *slot
        } else {
            *self.sparse.entry(id).or_insert(next)
        }
    }

    #[cold]
    fn try_grow(&mut self, required: usize, count: usize) {
        let size = required
            .next_power_of_two()
            .max(2 * self.dense.len())
            .max(16);
        // For larger tables require one third occupancy. Delay unsuccessful
        // retries geometrically so sparse streams do not rescan on each frame.
        if size > 1024 {
            let occupied = count - self.sparse.len();
            let needed = size.div_ceil(3).saturating_sub(occupied);
            if needed > 0
                && self
                    .sparse
                    .keys()
                    .filter(|&&id| (id as u64) < size as u64)
                    .take(needed)
                    .count()
                    < needed
            {
                self.retry_at = count + count / 3 + 1;
                return;
            }
        }
        self.dense.resize(size, EMPTY);
        if self.sparse.is_empty() {
            return;
        }
        self.sparse.retain(|&id, position| {
            if (id as u64) < size as u64 {
                self.dense[id as usize] = *position;
                false
            } else {
                true
            }
        });
        self.trim_sparse();
    }

    /// Rebuild the map in place during an edit. Drop oversized storage before
    /// reinsertion so deleting most states also releases a large dense table.
    pub fn reset(&mut self, remaining: usize) {
        if self.dense.len() > 4 * remaining {
            self.dense = Vec::new();
        } else {
            self.dense.fill(EMPTY);
        }
        self.sparse.clear();
        if self.sparse.capacity() > 4 * remaining {
            self.sparse = HashMap::new();
        }
        self.retry_at = 0;
    }

    pub fn trim_sparse(&mut self) {
        if self.sparse.capacity() > 3 * self.sparse.len() {
            self.sparse.shrink_to_fit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_migrates_existing_keys_without_renumbering() {
        let mut ids = IdMap::default();
        for (i, id) in [i64::MAX, 64, 0].into_iter().enumerate() {
            assert_eq!(ids.get_or_insert(id, i), i);
        }
        for n in 1..64 {
            assert_eq!(ids.get_or_insert(n, n as usize + 2), n as usize + 2);
        }
        assert_eq!(ids.get_or_insert(64, 66), 1);
        assert_eq!(ids.get(&i64::MAX), Some(&0));
        assert_eq!(ids.get(&-2), None);
        assert_eq!(ids.dense[64], 1);
        assert_eq!(ids.sparse.len(), 1);
        ids.reset(1);
        assert!(ids.dense.is_empty());
        assert_eq!(ids.get(&64), None);
        assert_eq!(ids.get(&i64::MAX), None);
    }

    #[test]
    fn one_moderate_key_does_not_allocate_a_sparse_table_of_slots() {
        let mut ids = IdMap::default();
        for i in 0..10_000 {
            ids.get_or_insert(i64::MAX - i as i64, i);
        }
        assert_eq!(ids.get_or_insert(19_999, 10_000), 10_000);
        assert!(ids.dense.is_empty());
        assert_eq!(ids.get(&19_999), Some(&10_000));
    }
}
