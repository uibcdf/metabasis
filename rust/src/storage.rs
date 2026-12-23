//! Integer representations used in the three specializations of the graph.

use std::hash::Hash;

/// Positions in Rust slices use usize. Only persisted graph references vary.
pub trait Slot: Copy + Default + Eq + Hash + Send + Sync {
    const CAPACITY: u64;
    fn from_position(position: usize) -> Self;
    fn position(self) -> usize;
}

impl Slot for u32 {
    const CAPACITY: u64 = u32::MAX as u64 + 1;

    fn from_position(position: usize) -> Self {
        Self::try_from(position).expect("preflighted graph index")
    }

    fn position(self) -> usize {
        self as usize
    }
}

impl Slot for u64 {
    // No vector can contain more than usize::MAX records.
    const CAPACITY: u64 = usize::MAX as u64;

    fn from_position(position: usize) -> Self {
        position as u64
    }

    fn position(self) -> usize {
        self as usize
    }
}

/// All arithmetic, even for compact edges, takes place in u64.
pub trait EdgeWeight: Copy + Default + Send + Sync {
    const LIMIT: u64;
    fn from_count(count: u64) -> Self;
    fn count(self) -> u64;
}

impl EdgeWeight for u32 {
    const LIMIT: u64 = u32::MAX as u64;

    fn from_count(count: u64) -> Self {
        Self::try_from(count).expect("preflighted compact edge count")
    }

    fn count(self) -> u64 {
        self as u64
    }
}

impl EdgeWeight for u64 {
    const LIMIT: u64 = u64::MAX;

    fn from_count(count: u64) -> Self {
        count
    }

    fn count(self) -> u64 {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Edge;

    #[test]
    fn compact_fields_can_use_the_last_unsigned_value() {
        let max = u32::MAX;
        assert_eq!(u32::CAPACITY, max as u64 + 1);
        let edge = Edge::<u32, u32>::new(max as usize, 0, max as u64);
        assert_eq!((edge.source, edge.weight), (max, max));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn large_endpoints_and_adjacency_ids_exceed_uint32() {
        let above = u32::MAX as usize + 1;
        let edge = Edge::<u64, u64>::new(above, above + 1, u64::MAX);
        assert_eq!(edge.source.position(), above);
        assert_eq!(edge.target.position(), above + 1);
        let mut outgoing = crate::adjacency::Outgoing::<u64>::default();
        for i in 0..10 {
            outgoing.push(u64::from_position(above + i));
        }
        assert_eq!(outgoing[9].position(), above + 9);
    }
}
