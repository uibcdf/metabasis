//! Sparse count graph. Indices remain stable during growth and are local to a graph.

use crate::adjacency::Outgoing;
use crate::id_map::IdMap;
use crate::labels::Labels;
use crate::storage::{EdgeWeight, Slot};
use std::collections::HashMap;
use std::sync::OnceLock;

// A short adjacency list is cheaper to scan than to duplicate in a hash table.
// Once a source exceeds this limit, index all its targets for subsequent lookups.
const LINEAR_LIMIT: usize = 8;

#[derive(Clone, Default)]
pub struct Node<I: Slot> {
    pub id: i64,
    pub weight: u64,
    pub outgoing: Outgoing<I>,
}

#[derive(Clone, Copy)]
pub struct Edge<I, W> {
    pub source: I,
    pub target: I,
    pub weight: W,
}

impl<I: Slot, W: EdgeWeight> Edge<I, W> {
    pub fn new(source: usize, target: usize, weight: u64) -> Self {
        Self {
            source: I::from_position(source),
            target: I::from_position(target),
            weight: W::from_count(weight),
        }
    }
}

/// A derived lookup with one contiguous slice per row. The iterator is
/// replayed once so construction only allocates the final two columns.
#[derive(Clone)]
pub struct RowIndex<T> {
    offsets: Vec<usize>,
    values: Vec<T>,
}

impl<T: Copy + Default> RowIndex<T> {
    pub fn build(n: usize, entries: impl Iterator<Item = (usize, T)> + Clone) -> Self {
        let mut offsets = vec![0; n + 1];
        for (row, _) in entries.clone() {
            offsets[row + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        // Reuse the row starts as cursors, then restore them from the row ends.
        let mut values = vec![T::default(); offsets[n]];
        for (row, value) in entries {
            values[offsets[row]] = value;
            offsets[row] += 1;
        }
        offsets.rotate_right(1);
        offsets[0] = 0;
        Self { offsets, values }
    }

    pub fn row(&self, index: usize) -> &[T] {
        // A frozen source catalogue can precede later additions to the graph.
        if index + 1 >= self.offsets.len() {
            return &[];
        }
        &self.values[self.offsets[index]..self.offsets[index + 1]]
    }

    pub fn sort_rows(&mut self)
    where
        T: Ord,
    {
        for pair in self.offsets.windows(2) {
            self.values[pair[0]..pair[1]].sort_unstable();
        }
    }
}

#[derive(Clone, Default)]
pub struct Graph<I: Slot, W: EdgeWeight> {
    pub nodes: Vec<Node<I>>,
    pub edges: Vec<Edge<I, W>>,
    pub indices: IdMap,
    pub labels: Labels,
    pub tracking: crate::mapping::Tracking,
    pub(crate) edge_indices: HashMap<(I, I), I>,
    pub incoming: OnceLock<RowIndex<I>>,
    pub last: Option<usize>,
    pub n_trajectories: u64,
    pub n_frames: u64,
    pub n_visits: u64,
    pub n_transitions: u64,
    // Only maintained for compact storage. A safe bound avoids pre-scanning
    // ordinary batches even when their cumulative transition count exceeds u32.
    pub max_edge_weight: u64,
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    pub fn incoming_index(&self) -> &RowIndex<I> {
        self.incoming.get_or_init(|| {
            RowIndex::build(
                self.nodes.len(),
                self.edges
                    .iter()
                    .enumerate()
                    .map(|(i, e)| (e.target.position(), I::from_position(i))),
            )
        })
    }

    pub fn invalidate_incoming(&mut self) {
        if self.incoming.get().is_some() {
            self.incoming.take();
        }
    }

    pub fn ensure_node(&mut self, id: i64) -> usize {
        let index = self.indices.get_or_insert(id, self.nodes.len());
        if index == self.nodes.len() {
            self.invalidate_incoming();
            self.nodes.push(Node {
                id,
                ..Node::default()
            });
        }
        index
    }

    pub fn record_visit(&mut self, index: usize, weight: u64) {
        self.nodes[index].weight += weight;
        self.n_visits += weight;
    }

    pub fn edge_index(&self, source: usize, target: usize) -> Option<usize> {
        let outgoing = &self.nodes[source].outgoing;
        if outgoing.len() <= LINEAR_LIMIT {
            outgoing
                .iter()
                .copied()
                .map(|i| i.position())
                .find(|&i| self.edges[i].target.position() == target)
        } else {
            self.edge_indices
                .get(&(I::from_position(source), I::from_position(target)))
                .map(|&i| i.position())
        }
    }

    pub fn record_transition(&mut self, source: usize, target: usize, weight: u64) {
        self.record_visit(source, weight);
        self.record_edge(source, target, weight);
    }

    // Rebuilding a graph aggregates visits separately from directed edge counts.
    pub(crate) fn record_edge(&mut self, source: usize, target: usize, weight: u64) {
        self.n_transitions += weight;
        if let Some(index) = self.edge_index(source, target) {
            self.increase_edge(index, weight);
            return;
        }

        self.insert_edge(source, target, weight);
    }

    /// Append a new edge after checking uniqueness and accounting for its count.
    pub(crate) fn insert_edge(&mut self, source: usize, target: usize, weight: u64) {
        self.invalidate_incoming();
        let edge = Edge::new(source, target, weight);
        self.index_edge(edge, self.edges.len());
        self.edges.push(edge);
    }

    pub(crate) fn increase_edge(&mut self, index: usize, weight: u64) {
        let count = self.edges[index].weight.count() + weight;
        self.edges[index].weight = W::from_count(count);
        if W::LIMIT < u64::MAX {
            self.max_edge_weight = self.max_edge_weight.max(count);
        }
    }

    pub(crate) fn index_edge(&mut self, edge: Edge<I, W>, index: usize) {
        if W::LIMIT < u64::MAX {
            self.max_edge_weight = self.max_edge_weight.max(edge.weight.count());
        }
        let index = I::from_position(index);
        let outgoing = &mut self.nodes[edge.source.position()].outgoing;
        if outgoing.len() == LINEAR_LIMIT {
            for &i in outgoing.iter() {
                self.edge_indices
                    .insert((edge.source, self.edges[i.position()].target), i);
            }
        }
        if outgoing.len() >= LINEAR_LIMIT {
            self.edge_indices.insert((edge.source, edge.target), index);
        }
        outgoing.push(index);
    }
}
