//! Validate an entire update before changing labels, counters or topology.
use crate::graph::Graph;
use crate::input::Block;
use crate::storage::{EdgeWeight, Slot};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

pub(crate) fn edge_overflow() -> PyErr {
    PyOverflowError::new_err("Edge weight exceeds uint32. Use standard or large storage.")
}

// Only allocate sets for potentially exhausted index spaces. Repeated new
// IDs and pairs consume one slot each across the entire batch.
struct Growth {
    nodes: HashSet<i64>,
    edges: HashSet<(i64, i64)>,
    free_nodes: u64,
    free_edges: u64,
}

impl Growth {
    fn new<I: Slot, W: EdgeWeight>(graph: &Graph<I, W>, capacity: u64) -> Self {
        Self {
            nodes: HashSet::new(),
            edges: HashSet::new(),
            free_nodes: capacity - graph.nodes.len() as u64,
            free_edges: capacity - graph.edges.len() as u64,
        }
    }

    fn needs_scan(&self, bound: u64) -> bool {
        bound > self.free_nodes.min(self.free_edges)
    }

    fn observe<I: Slot, W: EdgeWeight>(
        &mut self,
        graph: &Graph<I, W>,
        bound: u64,
        previous: Option<i64>,
        id: i64,
    ) -> PyResult<()> {
        if bound > self.free_nodes
            && !graph.indices.contains_key(&id)
            && self.nodes.insert(id)
            && self.nodes.len() as u64 > self.free_nodes
        {
            return Err(PyOverflowError::new_err(
                "Too many distinct nodes for uint32 indices",
            ));
        }
        if let Some(source) = previous.filter(|_| bound > self.free_edges) {
            if graph.existing_edge(source, id).is_none()
                && self.edges.insert((source, id))
                && self.edges.len() as u64 > self.free_edges
            {
                return Err(PyOverflowError::new_err(
                    "Too many distinct edges for uint32 indices",
                ));
            }
        }
        Ok(())
    }
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    fn existing_edge(&self, source: i64, target: i64) -> Option<usize> {
        self.edge_index(*self.indices.get(&source)?, *self.indices.get(&target)?)
    }

    pub(crate) fn check_visit(&self, i: i64, weight: u64) -> PyResult<()> {
        self.check_visits(weight)?;
        self.check_growth(1, [i], false, I::CAPACITY)
    }

    pub(crate) fn check_transition(&self, i: i64, j: i64, weight: u64) -> PyResult<()> {
        self.check_visits(weight)?;
        self.check_growth(2, [i, j], false, I::CAPACITY)?;
        if weight > W::LIMIT - self.max_edge_weight {
            let current = self
                .existing_edge(i, j)
                .map_or(0, |k| self.edges[k].weight.count());
            if weight > W::LIMIT - current {
                return Err(edge_overflow());
            }
        }
        Ok(())
    }

    // Every node weight, edge weight and the edge total are bounded by n_visits.
    // Check before inserting any nodes so an overflow leaves the graph intact.
    fn check_visits(&self, weight: u64) -> PyResult<()> {
        if weight > u64::MAX - self.n_visits {
            return Err(PyOverflowError::new_err(
                "Total visit weight exceeds uint64",
            ));
        }
        Ok(())
    }

    // Each frame can introduce at most one node and one edge. Only scan input
    // when this bound could exhaust the internal IDs. Duplicates still fit
    // even when every ID has already been assigned.
    fn check_growth(
        &self,
        bound: u64,
        states: impl IntoIterator<Item = i64>,
        continuing: bool,
        capacity: u64,
    ) -> PyResult<()> {
        let mut growth = Growth::new(self, capacity);
        if growth.needs_scan(bound) {
            let mut previous = if continuing {
                self.last.map(|i| self.nodes[i].id)
            } else {
                None
            };
            for id in states {
                if id == -1 {
                    previous = None;
                } else {
                    growth.observe(self, bound, previous, id)?;
                    previous = Some(id);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn check_batch(
        &self,
        blocks: &[Block<'_>],
        names: &[String],
        continuing: bool,
    ) -> PyResult<(u64, HashSet<i64>)> {
        let mut bound = 0_u64;
        let mut rows = 0_u64;
        for block in blocks {
            let (height, width) = block.shape();
            if height == 0 || width == 0 {
                return Err(PyValueError::new_err("Empty trajectory block"));
            }
            bound = bound
                .checked_add((height * width) as u64)
                .ok_or_else(|| PyOverflowError::new_err("Frame count exceeds uint64"))?;
            rows += height as u64;
        }
        if continuing && rows != 1 {
            return Err(PyValueError::new_err(
                "Expected one trajectory for continuation",
            ));
        }
        if !continuing && rows > u64::MAX - self.n_trajectories {
            return Err(PyOverflowError::new_err("Trajectory count exceeds uint64"));
        }
        let mut reserved = HashSet::new();
        let mut growth = Growth::new(self, I::CAPACITY);
        let check_growth = growth.needs_scan(bound);
        let check_counts = W::LIMIT < u64::MAX && bound > W::LIMIT - self.max_edge_weight;
        let check_totals = bound > u64::MAX - self.n_visits || bound > u64::MAX - self.n_frames;
        if names.is_empty() && !check_growth && !check_counts && !check_totals {
            return Ok((bound, reserved));
        }

        // Use negative codes as unique stand-ins for new labels. Existing
        // labels must resolve before checking individual pairs for overflow.
        let mut previous = if continuing {
            self.last.map(|i| self.nodes[i].id)
        } else {
            None
        };
        let mut pending = HashMap::new();
        let mut frames = 0_u64;
        let mut visits = 0_u64;
        for block in blocks {
            block.scan(&mut |id| {
                if id == -1 {
                    previous = None;
                    return Ok(());
                }
                let id = if id < -1 {
                    let name = names
                        .get((id.unsigned_abs() - 2) as usize)
                        .ok_or_else(|| PyValueError::new_err("Invalid trajectory label code"))?;
                    self.labels.id(name).unwrap_or(id)
                } else {
                    if !names.is_empty() {
                        reserved.insert(id);
                    }
                    id
                };
                if check_growth {
                    growth.observe(self, bound, previous, id)?;
                }
                if check_totals {
                    frames += 1;
                    visits += u64::from(previous.is_some());
                }
                if let Some(source) = previous.filter(|_| check_counts) {
                    let current = self
                        .existing_edge(source, id)
                        .map_or(0, |k| self.edges[k].weight.count());
                    if bound > W::LIMIT - current {
                        let count = pending.entry((source, id)).or_insert(current);
                        if *count == W::LIMIT {
                            return Err(edge_overflow());
                        }
                        *count += 1;
                    }
                }
                previous = Some(id);
                Ok(())
            })?;
        }
        if frames > u64::MAX - self.n_frames {
            return Err(PyOverflowError::new_err("Frame count exceeds uint64"));
        }
        self.check_visits(visits)?;
        Ok((bound, reserved))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_checks_distinct_records_at_capacity() {
        // Model a full two-slot index without allocating billions of records.
        let mut graph = Graph::<u32, u64>::default();
        graph.append_frames(&[0, 0, i64::MAX]);
        assert!(graph.check_growth(4, [0, 0, 0, i64::MAX], false, 2).is_ok());
        assert!(graph.check_growth(1, [42], false, 2).is_err());
        assert!(graph.check_growth(1, [0], true, 2).is_err());
        assert!(graph.check_growth(2, [-1, 0], true, 2).is_ok());
        assert!(graph
            .check_growth(2, [i64::MAX, i64::MAX], false, 2)
            .is_err());
        assert_eq!(graph.last, Some(1));
        assert_eq!(graph.n_visits, 2);
    }

    #[test]
    fn growth_deduplicates_new_nodes_and_pairs_across_segments() {
        let mut graph = Graph::<u32, u64>::default();
        graph.append_frames(&[7, 7]);
        assert!(graph
            .check_growth(6, [7, 9, -1, 7, 9, -1], false, 2)
            .is_ok());
        assert!(graph.check_growth(3, [7, 9, 7], false, 2).is_err());
        assert!(graph.check_growth(3, [8, -1, 9], false, 2).is_err());
    }
}
