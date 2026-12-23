//! Transform graph records directly while preserving count invariants.

use crate::graph::{Edge, Graph, Node};
use crate::limits::edge_overflow;
use crate::storage::{EdgeWeight, Slot};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

// Neither marker can be a valid index into a Rust vector. Each entry starts
// as a group number or a marker, then becomes a compact index or REMOVED.
const UNCHANGED: usize = usize::MAX;
const REMOVED: usize = usize::MAX - 1;

struct Grouping {
    mapping: Vec<usize>,
    group_ids: Vec<i64>,
    count: usize,
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    /// Preserve insertion order and the streaming endpoint. The destination
    /// owns its adjacency lists and any optional reverse index.
    pub fn converted<J: Slot, V: EdgeWeight>(&self) -> PyResult<Graph<J, V>> {
        if self.nodes.len() as u64 > J::CAPACITY || self.edges.len() as u64 > J::CAPACITY {
            return Err(PyOverflowError::new_err(
                "Graph exceeds the target index capacity",
            ));
        }
        if V::LIMIT < W::LIMIT
            && self.n_transitions > V::LIMIT
            && self.edges.iter().any(|e| e.weight.count() > V::LIMIT)
        {
            return Err(edge_overflow());
        }
        let mut result = Graph::<J, V> {
            nodes: self
                .nodes
                .iter()
                .map(|n| Node {
                    id: n.id,
                    weight: n.weight,
                    ..Node::default()
                })
                .collect(),
            indices: self.indices.clone(),
            labels: self.labels.clone(),
            tracking: self.tracking.clone(),
            edges: Vec::with_capacity(self.edges.len()),
            last: self.last,
            n_frames: self.n_frames,
            n_trajectories: self.n_trajectories,
            n_visits: self.n_visits,
            n_transitions: self.n_transitions,
            ..Graph::default()
        };
        result.edge_indices.reserve(self.edge_indices.len());
        for e in &self.edges {
            let edge = Edge::new(e.source.position(), e.target.position(), e.weight.count());
            result.index_edge(edge, result.edges.len());
            result.edges.push(edge);
        }
        if self.incoming.get().is_some() {
            result.incoming_index();
        }
        Ok(result)
    }

    fn grouping(&self, groups: &[Vec<i64>], ids: Option<&[i64]>) -> PyResult<Grouping> {
        if ids.is_some_and(|ids| ids.len() != groups.len()) {
            return Err(PyValueError::new_err("Expected one new ID per group"));
        }
        let mut mapping = vec![UNCHANGED; self.nodes.len()];
        let mut group_ids = Vec::with_capacity(groups.len());
        let mut fresh = HashSet::new();
        let mut count = self.nodes.len();
        for (group, members) in groups.iter().enumerate() {
            let Some(&first) = members.first() else {
                return Err(PyValueError::new_err("A node group cannot be empty"));
            };
            for &id in members {
                let index = self.index(id)?;
                if mapping[index] != UNCHANGED {
                    return Err(PyValueError::new_err(format!("Repeated group member {id}")));
                }
                mapping[index] = group;
            }
            let group_id = ids.map_or(first, |ids| ids[group]);
            let valid = match self.indices.get(&group_id) {
                Some(&index) => mapping[index] == group,
                None => fresh.insert(group_id),
            };
            if !valid {
                return Err(PyValueError::new_err(format!(
                    "Conflicting group ID {group_id}"
                )));
            }
            group_ids.push(group_id);
            count -= members.len() - 1;
        }
        if self.n_transitions > W::LIMIT && count < self.nodes.len() {
            self.check_group_weights(groups, &mapping)?;
        }
        Ok(Grouping {
            mapping,
            group_ids,
            count,
        })
    }

    fn check_group_weights(&self, groups: &[Vec<i64>], mapping: &[usize]) -> PyResult<()> {
        // A pair of groups can combine at most |A| * |B| distinct edges.
        let largest = groups.iter().map(Vec::len).max().unwrap_or(1) as u64;
        if self
            .max_edge_weight
            .saturating_mul(largest)
            .saturating_mul(largest)
            <= W::LIMIT
        {
            return Ok(());
        }

        // Only edges incident to a merged node can coalesce. Use one
        // member's old index as the key even when the public ID is new.
        let representative = |i: usize| {
            if mapping[i] == UNCHANGED {
                i
            } else {
                *self
                    .indices
                    .get(&groups[mapping[i]][0])
                    .expect("validated group member")
            }
        };
        let mut sums = HashMap::new();
        for edge in &self.edges {
            let source = edge.source.position();
            let target = edge.target.position();
            if mapping[source] == UNCHANGED && mapping[target] == UNCHANGED {
                continue;
            }
            let key = (representative(source), representative(target));
            let total = sums.entry(key).or_insert(0_u64);
            *total += edge.weight.count();
            if *total > W::LIMIT {
                return Err(edge_overflow());
            }
        }
        Ok(())
    }

    // Only edges incident on a merged row can coincide after relabeling.
    #[inline]
    fn coalesce(&mut self, merged: &[bool], source: usize, target: usize, weight: u64) -> bool {
        if !merged.is_empty() && (merged[source] || merged[target]) {
            if let Some(index) = self.edge_index(source, target) {
                self.increase_edge(index, weight);
                return true;
            }
        }
        false
    }

    pub fn grouped_counts(&self, groups: &[Vec<i64>], ids: Option<&[i64]>) -> PyResult<Self> {
        let Grouping {
            mut mapping,
            group_ids,
            count,
        } = self.grouping(groups, ids)?;
        let mut result = Self::default();
        result.nodes.reserve_exact(count);
        result.n_frames = self.n_frames;
        result.n_trajectories = self.n_trajectories;
        result.n_transitions = self.n_transitions;
        let mut merged = vec![false; count];
        for (node, entry) in self.nodes.iter().zip(&mut mapping) {
            let id = if *entry == UNCHANGED {
                node.id
            } else {
                group_ids[*entry]
            };
            let row = result.ensure_node(id);
            if *entry != UNCHANGED && groups[*entry].len() > 1 {
                merged[row] = true;
            }
            *entry = row;
            result.record_visit(*entry, node.weight);
        }
        result.labels = self.labels.copy_for(&result.indices);
        result.tracking = if groups.is_empty() {
            self.tracking.clone()
        } else {
            self.frozen_snapshot()
        };
        if !groups.is_empty() {
            result.tracking.remap(&mapping, REMOVED);
        }
        result.last = self.last.map(|i| mapping[i]);
        for edge in &self.edges {
            let source = mapping[edge.source.position()];
            let target = mapping[edge.target.position()];
            if !result.coalesce(&merged, source, target, edge.weight.count()) {
                result.insert_edge(source, target, edge.weight.count());
            }
        }
        Ok(result)
    }

    pub fn merge_groups(&mut self, groups: &[Vec<i64>], ids: Option<&[i64]>) -> PyResult<()> {
        if groups.is_empty() && ids.is_none_or(<[i64]>::is_empty) {
            return Ok(());
        }
        let plan = self.grouping(groups, ids)?;
        self.compact(plan.mapping, &plan.group_ids, plan.count);
        Ok(())
    }

    pub fn remove(&mut self, ids: &[i64]) -> PyResult<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut mapping = vec![UNCHANGED; self.nodes.len()];
        let mut remaining = self.nodes.len();
        for &id in ids {
            let entry = &mut mapping[self.index(id)?];
            if *entry != REMOVED {
                *entry = REMOVED;
                remaining -= 1;
            }
        }
        self.compact(mapping, &[], remaining);
        Ok(())
    }

    // Validate all IDs before entering this infallible pass. The write cursor
    // never overtakes the read cursor, so both buffers can be reused.
    fn compact(&mut self, mut mapping: Vec<usize>, group_ids: &[i64], remaining: usize) {
        self.invalidate_incoming();
        self.freeze();
        self.indices.reset(remaining);
        // An edge can coalesce only when one endpoint represents multiple nodes.
        let mut merged = if group_ids.is_empty() {
            Vec::new()
        } else {
            vec![false; remaining]
        };
        let mut kept = 0;
        for (old, entry) in mapping.iter_mut().enumerate() {
            let id = match *entry {
                REMOVED => {
                    self.n_visits -= self.nodes[old].weight;
                    continue;
                }
                UNCHANGED => self.nodes[old].id,
                group => group_ids[group],
            };
            let index = self.indices.get_or_insert(id, kept);
            if index == kept {
                self.nodes.swap(old, kept);
                self.nodes[kept].id = id;
                self.nodes[kept].outgoing.clear();
                kept += 1;
            } else {
                merged[index] = true;
                self.nodes[index].weight += self.nodes[old].weight;
            }
            *entry = index;
        }
        debug_assert_eq!(kept, remaining);
        self.tracking.remap(&mapping, REMOVED);
        self.nodes.truncate(kept);
        self.labels.retain(&self.indices);
        self.last = self.last.map(|i| mapping[i]).filter(|&i| i != REMOVED);
        self.edge_indices.clear();
        self.max_edge_weight = 0;
        let mut written = 0;
        for old in 0..self.edges.len() {
            let edge = self.edges[old];
            let source = mapping[edge.source.position()];
            let target = mapping[edge.target.position()];
            if source == REMOVED || target == REMOVED {
                self.n_transitions -= edge.weight.count();
                // Removed sources have already lost their entire weight.
                if source != REMOVED {
                    self.nodes[source].weight -= edge.weight.count();
                    self.n_visits -= edge.weight.count();
                }
                continue;
            }
            if self.coalesce(&merged, source, target, edge.weight.count()) {
                continue;
            }
            let updated = Edge::new(source, target, edge.weight.count());
            self.edges[written] = updated;
            self.index_edge(updated, written);
            written += 1;
        }
        self.edges.truncate(written);
        // Retain growth capacity for small edits, release oversized buffers.
        if self.nodes.capacity() > 2 * kept {
            self.nodes.shrink_to_fit();
        }
        self.indices.trim_sparse();
        if self.edges.capacity() > 2 * written {
            self.edges.shrink_to_fit();
        }
        if self.edge_indices.capacity() > 2 * self.edge_indices.len() {
            self.edge_indices.shrink_to_fit();
        }
        for node in &mut self.nodes {
            node.outgoing.trim();
        }
    }

    pub fn visit_selection(
        &self,
        nodes: Option<&[i64]>,
        mut visit: impl FnMut((i64, u64)),
    ) -> PyResult<()> {
        match nodes {
            Some(ids) => {
                for &id in ids {
                    visit((id, self.nodes[self.index(id)?].weight));
                }
            }
            None => {
                for node in &self.nodes {
                    visit((node.id, node.weight));
                }
            }
        }
        Ok(())
    }

    fn outgoing_indices(
        &self,
        source: usize,
        include_self: bool,
    ) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.nodes[source]
            .outgoing
            .iter()
            .filter_map(move |&index| {
                let edge = &self.edges[index.position()];
                let target = edge.target.position();
                (include_self || target != source).then(|| (target, edge.weight.count()))
            })
    }

    pub fn outgoing_counts(
        &self,
        source: usize,
        include_self: bool,
    ) -> impl Iterator<Item = (i64, u64)> + '_ {
        self.outgoing_indices(source, include_self)
            .map(|(target, weight)| (self.nodes[target].id, weight))
    }

    /// One candidate per source in discovery order. Select an observed edge first,
    /// then compare the node weights. No retries or path tracing.
    pub fn ascent_candidates(&self) -> Vec<i64> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                self.outgoing_indices(i, false)
                    .filter(|&(_, count)| count > 0)
                    .min_by(|&(a, wa), &(b, wb)| {
                        wb.cmp(&wa)
                            .then_with(|| self.nodes[a].id.cmp(&self.nodes[b].id))
                    })
                    .filter(|&(target, _)| self.nodes[target].weight > node.weight)
                    .map_or(node.id, |(target, _)| self.nodes[target].id)
            })
            .collect()
    }
}

// Equal counts favor the smaller public ID, independently of discovery order.
pub fn rank(&(id, weight): &(i64, u64)) -> (Reverse<u64>, i64) {
    (Reverse(weight), id)
}

pub fn ordered_ids(mut entries: Vec<(i64, u64)>) -> Vec<i64> {
    entries.sort_unstable_by_key(rank);
    entries.into_iter().map(|(id, _)| id).collect()
}
