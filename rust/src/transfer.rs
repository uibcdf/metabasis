//! Bounded snapshot transfers. Only populate a private, unpublished graph.
use crate::graph::Graph;
use crate::mapping::{Tracking, GAP};
use crate::storage::{EdgeWeight, Slot};
use crate::NodeRef;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyKeyError, PyMemoryError, PyOverflowError, PyValueError};
use pyo3::prelude::*;

pub type Column<'py, T> = Bound<'py, PyArray1<T>>;
pub type NodeBlock<'py> = (
    Column<'py, i64>,
    Column<'py, u64>,
    Column<'py, u64>,
    Vec<(i64, String, usize)>,
);
pub type MapBlock<'py> = (Column<'py, i64>, Column<'py, i64>, Vec<(i64, String)>);

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    pub fn source_id(&self, state: NodeRef) -> PyResult<i64> {
        if matches!(self.tracking, Tracking::Off) {
            return Err(invalid("Microstate tracking is disabled"));
        }
        let id = match state {
            NodeRef::Id(id) => id,
            NodeRef::Label(name) => self
                .source_labels()
                .id(&name)
                .ok_or_else(|| PyKeyError::new_err(name))?,
        };
        self.assignment(id).ok_or_else(|| PyKeyError::new_err(id))?;
        Ok(id)
    }

    pub fn export_nodes<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<NodeBlock<'py>> {
        let rows = self
            .nodes
            .get(start..stop)
            .ok_or_else(|| invalid("Invalid node range"))?;
        let mut ids = Vec::with_capacity(rows.len());
        let mut weights = Vec::with_capacity(rows.len());
        let mut degrees = Vec::with_capacity(rows.len());
        let mut labels = Vec::new();
        for (offset, n) in rows.iter().enumerate() {
            ids.push(n.id);
            weights.push(n.weight);
            degrees.push(n.outgoing.len() as u64);
            if let Some(label) = self.labels.label(n.id) {
                labels.push((n.id, label.to_owned(), start + offset));
            }
        }
        Ok((
            ids.into_pyarray(py),
            weights.into_pyarray(py),
            degrees.into_pyarray(py),
            labels,
        ))
    }

    pub fn export_edges(
        &self,
        start: usize,
        skip: usize,
        length: usize,
    ) -> PyResult<(Vec<u64>, Vec<u64>)> {
        if length > self.edges.len() || start > self.nodes.len() {
            return Err(invalid("Invalid edge range"));
        }
        let mut targets = Vec::with_capacity(length);
        let mut weights = Vec::with_capacity(length);
        for (row, node) in self.nodes[start..].iter().enumerate() {
            let begin = if row == 0 { skip } else { 0 };
            for index in node
                .outgoing
                .iter()
                .skip(begin)
                .take(length - targets.len())
            {
                let edge = self.edges[index.position()];
                targets.push(edge.target.position() as u64);
                weights.push(edge.weight.count());
            }
            if targets.len() == length {
                break;
            }
        }
        if targets.len() != length {
            return Err(invalid("Incomplete edge range"));
        }
        Ok((targets, weights))
    }

    pub fn export_map<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<MapBlock<'py>> {
        let mut ids = Vec::new();
        let mut targets = Vec::new();
        let mut labels = Vec::new();
        for i in start..stop {
            let id = match &self.tracking {
                Tracking::Frozen(c) => c.ids.get(i).copied(),
                _ => self.nodes.get(i).map(|n| n.id),
            }
            .ok_or_else(|| invalid("Invalid source row"))?;
            ids.push(id);
            targets.push(
                self.assignment(id)
                    .ok_or_else(|| invalid("Tracking is disabled"))?,
            );
            if let Some(label) = self.source_labels().label(id) {
                labels.push((id, label.to_owned()));
            }
        }
        Ok((ids.into_pyarray(py), targets.into_pyarray(py), labels))
    }

    pub fn import_nodes(&mut self, ids: &[i64], weights: &[u64]) -> PyResult<()> {
        if ids.len() != weights.len() || ids.len() as u64 > I::CAPACITY - self.nodes.len() as u64 {
            return Err(invalid("Invalid node block size"));
        }
        self.nodes
            .try_reserve(ids.len())
            .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
        for (&id, &weight) in ids.iter().zip(weights) {
            if id < 0 || self.indices.contains_key(&id) {
                return Err(invalid("Invalid or duplicate public ID"));
            }
            self.check_visit(id, weight)?;
            let row = self.ensure_node(id);
            self.record_visit(row, weight);
        }
        Ok(())
    }

    pub fn import_edges(
        &mut self,
        sources: &[u64],
        targets: &[u64],
        weights: &[u64],
        mut strength: u64,
    ) -> PyResult<u64> {
        if targets.len() != weights.len()
            || sources.len() != weights.len()
            || targets.len() as u64 > I::CAPACITY - self.edges.len() as u64
        {
            return Err(invalid("Invalid edge block size"));
        }
        self.edges
            .try_reserve(weights.len())
            .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
        for ((&s, &t), &w) in sources.iter().zip(targets).zip(weights) {
            if s >= self.nodes.len() as u64 || t >= self.nodes.len() as u64 {
                return Err(invalid("Invalid edge endpoint"));
            }
            let (s, t) = (s as usize, t as usize);
            if !self.edges.last().is_some_and(|e| e.source.position() == s) {
                strength = 0;
            }
            if w > W::LIMIT || w > u64::MAX - self.n_transitions {
                return Err(PyOverflowError::new_err(
                    "Transition count exceeds storage capacity",
                ));
            }
            if self.edge_index(s, t).is_some() {
                return Err(invalid("Duplicate target in CSR row"));
            }
            strength = strength
                .checked_add(w)
                .ok_or_else(|| invalid("Outgoing sum overflow"))?;
            if strength > self.nodes[s].weight {
                return Err(invalid("Outgoing strength exceeds node weight"));
            }
            self.n_transitions += w;
            self.insert_edge(s, t, w);
        }
        Ok(strength)
    }

    pub fn import_map(&mut self, ids: &[i64], targets: &[i64]) -> PyResult<()> {
        if ids.len() != targets.len() {
            return Err(invalid("Mismatched mapping columns"));
        }
        if matches!(self.tracking, Tracking::Identity) {
            self.tracking = Tracking::Frozen(Box::default());
        }
        let Tracking::Frozen(c) = &mut self.tracking else {
            return Err(invalid("Tracking disabled"));
        };
        for (&id, &target) in ids.iter().zip(targets) {
            if id < 0 || c.ids.last().is_some_and(|&p| p >= id) {
                return Err(invalid("Unsorted or invalid source ID"));
            }
            let row = if target == -1 {
                GAP
            } else {
                *self
                    .indices
                    .get(&target)
                    .ok_or_else(|| invalid("Unknown mapped node"))?
            };
            c.indices.get_or_insert(id, c.ids.len());
            c.ids.push(id);
            c.rows.push(row);
        }
        Ok(())
    }

    pub fn import_labels(&mut self, pairs: Vec<(i64, String)>, source: bool) -> PyResult<()> {
        let (indices, labels) = if source {
            let Tracking::Frozen(c) = &mut self.tracking else {
                return Err(invalid("Expected frozen source labels"));
            };
            (&c.indices, &mut c.labels)
        } else {
            (&self.indices, &mut self.labels)
        };
        for (id, name) in pairs {
            if !indices.contains_key(&id) || labels.label(id).is_some() || name.trim().is_empty() {
                return Err(invalid("Invalid label or owner"));
            }
            labels
                .set(id, &name)
                .map_err(|_| invalid("Duplicate label"))?;
        }
        Ok(())
    }
}
