//! Read-only queries over public IDs. Returned arrays own their buffers, so
//! growing or compacting the graph cannot invalidate arrays held by Python.
use crate::graph::Graph;
use crate::storage::{EdgeWeight, Slot};
use crate::transfer::Column;
use crate::NodeIds;
use numpy::PyArrayMethods;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

pub type Nodes<'py> = (Column<'py, i64>, Column<'py, u64>);
pub type Edges<'py> = (Column<'py, i64>, Column<'py, i64>, Column<'py, u64>);

impl NodeIds<'_> {
    /// Borrow contiguous NumPy IDs directly for the duration of a query.
    pub fn with_ids<I: Slot, W: EdgeWeight, T>(
        self,
        graph: &Graph<I, W>,
        f: impl FnOnce(&[i64]) -> PyResult<T>,
    ) -> PyResult<T> {
        if let Self::Array(array) = self {
            let values = array.try_readonly()?;
            if let Ok(slice) = values.as_slice() {
                f(slice)
            } else {
                f(&values.as_array().to_vec())
            }
        } else {
            f(&self.resolve(graph)?)
        }
    }
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    pub fn selected_weights(&self, ids: Option<NodeIds<'_>>) -> PyResult<Vec<u64>> {
        match ids {
            None => Ok(self.nodes.iter().map(|n| n.weight).collect()),
            Some(keys) => keys.with_ids(self, |ids| {
                ids.iter()
                    .map(|&id| Ok(self.nodes[self.index(id)?].weight))
                    .collect()
            }),
        }
    }

    pub fn outgoing_strength(&self, row: usize) -> u64 {
        if self.n_visits == self.n_transitions {
            return self.nodes[row].weight;
        }
        self.nodes[row]
            .outgoing
            .iter()
            .map(|i| self.edges[i.position()].weight.count())
            .sum()
    }

    pub fn pair_values<T>(
        &self,
        sources: NodeIds<'_>,
        targets: NodeIds<'_>,
        mut convert: impl FnMut(usize, u64) -> T,
    ) -> PyResult<Vec<T>> {
        sources.with_ids(self, |src| {
            targets.with_ids(self, |dst| {
                if src.len() != dst.len() {
                    return Err(PyValueError::new_err(
                        "Expected equally long sources and targets",
                    ));
                }
                src.iter()
                    .zip(dst)
                    .map(|(&s, &t)| {
                        let row = self.index(s)?;
                        let weight = self
                            .edge_index(row, self.index(t)?)
                            .map_or(0, |i| self.edges[i].weight.count());
                        Ok(convert(row, weight))
                    })
                    .collect()
            })
        })
    }

    pub fn pair_probabilities(
        &self,
        sources: NodeIds<'_>,
        targets: NodeIds<'_>,
    ) -> PyResult<Vec<f64>> {
        // Explicit visits have no successor. Scan a requested row at most once.
        let mut sums = HashMap::new();
        self.pair_values(sources, targets, |row, count| {
            let strength = if self.n_visits == self.n_transitions {
                self.nodes[row].weight
            } else {
                *sums
                    .entry(row)
                    .or_insert_with(|| self.outgoing_strength(row))
            };
            if strength == 0 {
                f64::NAN
            } else {
                count as f64 / strength as f64
            }
        })
    }

    pub fn node_block(&self, start: usize, stop: usize) -> PyResult<(Vec<i64>, Vec<u64>)> {
        let nodes = self
            .nodes
            .get(start..stop)
            .ok_or_else(|| PyValueError::new_err("Invalid node range"))?;
        Ok(nodes.iter().map(|n| (n.id, n.weight)).unzip())
    }

    pub fn edge_block(
        &self,
        start: usize,
        stop: usize,
    ) -> PyResult<(Vec<i64>, Vec<i64>, Vec<u64>)> {
        let edges = self
            .edges
            .get(start..stop)
            .ok_or_else(|| PyValueError::new_err("Invalid edge range"))?;
        let mut sources = Vec::with_capacity(edges.len());
        let mut targets = Vec::with_capacity(edges.len());
        let mut weights = Vec::with_capacity(edges.len());
        for edge in edges {
            sources.push(self.nodes[edge.source.position()].id);
            targets.push(self.nodes[edge.target.position()].id);
            weights.push(edge.weight.count());
        }
        Ok((sources, targets, weights))
    }
}
