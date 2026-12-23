//! Compact references to the shared array of edge records.

use crate::storage::Slot;
use std::ops::Deref;

// Seven IDs and the length fit in the same enum size as six on x86-64.
// This storage threshold is independent of the edge lookup threshold.
const INLINE_CAPACITY: usize = 7;

#[derive(Clone)]
pub enum Outgoing<I> {
    Inline { len: u8, ids: [I; INLINE_CAPACITY] },
    Heap(Vec<I>),
}

impl<I: Slot> Default for Outgoing<I> {
    fn default() -> Self {
        Self::Inline {
            len: 0,
            ids: [I::default(); INLINE_CAPACITY],
        }
    }
}

impl<I> Deref for Outgoing<I> {
    type Target = [I];

    #[inline]
    fn deref(&self) -> &[I] {
        match self {
            Self::Inline { len, ids } => &ids[..*len as usize],
            Self::Heap(ids) => ids,
        }
    }
}

impl<I: Slot> Outgoing<I> {
    #[inline]
    pub fn push(&mut self, index: I) {
        match self {
            Self::Inline { len, ids } if (*len as usize) < ids.len() => {
                ids[*len as usize] = index;
                *len += 1;
            }
            Self::Inline { ids, .. } => {
                let mut v = Vec::with_capacity(INLINE_CAPACITY * 2);
                v.extend_from_slice(ids);
                v.push(index);
                *self = Self::Heap(v);
            }
            Self::Heap(ids) => ids.push(index),
        }
    }

    // Keep existing allocations while compaction rebuilds outgoing lists.
    pub fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(ids) => ids.clear(),
        }
    }

    pub fn trim(&mut self) {
        if let Self::Heap(v) = self {
            if v.len() <= INLINE_CAPACITY {
                let mut ids = [I::default(); INLINE_CAPACITY];
                ids[..v.len()].copy_from_slice(v);
                *self = Self::Inline {
                    len: v.len() as u8,
                    ids,
                };
            } else if v.capacity() > 4 * v.len() {
                v.shrink_to_fit();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outgoing_spills_and_returns_inline_after_an_edit() {
        let mut list = Outgoing::default();
        for i in 0..INLINE_CAPACITY as u32 {
            list.push(i);
        }
        assert!(matches!(list, Outgoing::Inline { .. }));
        list.push(u32::MAX);
        assert!(matches!(list, Outgoing::Heap(_)));
        assert_eq!(list[INLINE_CAPACITY], u32::MAX);
        let copy = list.clone();
        list.clear();
        list.push(42);
        list.trim();
        assert!(matches!(list, Outgoing::Inline { .. }));
        assert_eq!(&*list, &[42]);
        assert_eq!(copy.len(), INLINE_CAPACITY + 1);
        assert_eq!(copy[0], 0);
    }
}
