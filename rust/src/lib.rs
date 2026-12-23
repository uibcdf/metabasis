//! Python bindings for the sparse transition count graph.

mod adjacency;
mod counting;
mod graph;
mod id_map;
mod input;
mod labels;
mod limits;
mod mapping;
mod operations;
mod query;
mod storage;
mod transfer;

use graph::Graph;
use input::Block;
use mapping::Tracking;
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1};
use operations::{ordered_ids, rank};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyDict};
use storage::{EdgeWeight, Slot};

#[derive(Clone)]
enum Storage {
    Standard(Graph<u32, u64>),
    Compact(Graph<u32, u32>),
    Large(Graph<u64, u64>),
}

#[derive(Clone)]
#[pyclass(module = "metabasis._rust", skip_from_py_object)]
struct CountGraph(Storage);

// Dispatch once per Python call. The inner counting and traversal loops are
// monomorphized for the chosen representation.
macro_rules! with_graph {
    ($storage:expr, $g:ident, $body:expr) => {
        match $storage {
            Storage::Standard($g) => $body,
            Storage::Compact($g) => $body,
            Storage::Large($g) => $body,
        }
    };
}

#[derive(FromPyObject)]
enum NodeRef {
    #[pyo3(transparent)]
    Id(i64),
    #[pyo3(transparent)]
    Label(String),
}

impl NodeRef {
    fn resolve<I: Slot, W: EdgeWeight>(self, graph: &Graph<I, W>) -> PyResult<i64> {
        match self {
            Self::Id(id) => Ok(id),
            Self::Label(label) => graph.get_id(&label),
        }
    }
}

// Keep the numeric paths for arrays and lists without allocating NodeRefs.
#[derive(FromPyObject)]
enum NodeIds<'py> {
    #[pyo3(transparent)]
    Array(Bound<'py, PyArray1<i64>>),
    #[pyo3(transparent)]
    Sequence(Vec<i64>),
    #[pyo3(transparent)]
    Mixed(Vec<NodeRef>),
}

impl NodeIds<'_> {
    fn resolve<I: Slot, W: EdgeWeight>(self, graph: &Graph<I, W>) -> PyResult<Vec<i64>> {
        match self {
            Self::Array(array) => Ok(array.try_readonly()?.as_array().to_vec()),
            Self::Sequence(ids) => Ok(ids),
            Self::Mixed(nodes) => nodes.into_iter().map(|n| n.resolve(graph)).collect(),
        }
    }
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    fn get_id(&self, label: &str) -> PyResult<i64> {
        self.labels
            .id(label)
            .ok_or_else(|| PyKeyError::new_err(label.to_owned()))
    }

    fn prepare_incoming(&self, py: Python<'_>) {
        if self.incoming.get().is_none() {
            py.detach(|| {
                self.incoming_index();
            });
        }
    }

    fn index(&self, id: i64) -> PyResult<usize> {
        self.indices
            .get(&id)
            .copied()
            .ok_or_else(|| PyKeyError::new_err(id))
    }

    fn node_index(&self, node: NodeRef) -> PyResult<usize> {
        self.index(node.resolve(self)?)
    }
}

#[pymethods]
impl CountGraph {
    #[new]
    #[pyo3(signature = (trajectories, labels=Vec::new(), storage="standard", track_microstates=false))]
    fn new(
        py: Python<'_>,
        trajectories: Vec<Block<'_>>,
        labels: Vec<String>,
        storage: &str,
        track_microstates: bool,
    ) -> PyResult<Self> {
        let mut graph = Self(match storage {
            "standard" => Storage::Standard(Graph::default()),
            "compact" => Storage::Compact(Graph::default()),
            "large" => Storage::Large(Graph::default()),
            _ => return Err(PyValueError::new_err("Unknown storage mode")),
        });
        if track_microstates {
            with_graph!(&mut graph.0, g, g.tracking = Tracking::Identity);
        }
        graph.add_trajectories(py, trajectories, labels)?;
        Ok(graph)
    }

    #[getter]
    fn track_microstates(&self) -> bool {
        with_graph!(&self.0, g, !matches!(g.tracking, Tracking::Off))
    }

    #[getter]
    fn mapping_info(&self) -> (bool, usize) {
        with_graph!(
            &self.0,
            g,
            match &g.tracking {
                Tracking::Frozen(c) => (true, c.ids.len()),
                _ => (false, g.nodes.len()),
            }
        )
    }

    fn source_id(&self, state: NodeRef) -> PyResult<i64> {
        with_graph!(&self.0, g, g.source_id(state))
    }

    fn source_label(&self, id: i64) -> Option<String> {
        with_graph!(&self.0, g, g.source_labels().label(id).map(str::to_owned))
    }

    #[getter]
    fn has_microstate_index(&self) -> bool {
        with_graph!(
            &self.0,
            g,
            matches!(&g.tracking, Tracking::Frozen(c) if c.members.get().is_some())
        )
    }

    fn build_microstate_index(&self, py: Python<'_>) -> PyResult<()> {
        with_graph!(&self.0, g, {
            match &g.tracking {
                Tracking::Off => {
                    return Err(PyValueError::new_err("Microstate tracking is disabled"))
                }
                Tracking::Identity => (),
                Tracking::Frozen(c) => py.detach(|| {
                    c.members(g.nodes.len());
                }),
            }
            Ok(())
        })
    }

    fn drop_microstate_index(&mut self) {
        with_graph!(&mut self.0, g, {
            if let Tracking::Frozen(c) = &mut g.tracking {
                c.members.take();
            }
        })
    }

    fn microstates_of_node<'py>(
        &self,
        py: Python<'py>,
        node: NodeRef,
    ) -> PyResult<transfer::Column<'py, i64>> {
        let ids = with_graph!(&self.0, g, {
            if matches!(g.tracking, Tracking::Off) {
                return Err(PyValueError::new_err("Microstate tracking is disabled"));
            }
            let row = g.node_index(node)?;
            match &g.tracking {
                Tracking::Frozen(c) => py.detach(|| c.members(g.nodes.len()).row(row).to_vec()),
                _ => vec![g.nodes[row].id],
            }
        });
        Ok(ids.into_pyarray(py))
    }

    fn node_for_microstate(&self, state: NodeRef) -> PyResult<i64> {
        with_graph!(&self.0, g, {
            let id = g.source_id(state)?;
            g.assignment(id).ok_or_else(|| PyKeyError::new_err(id))
        })
    }

    /// Check linked numeric archive IDs without allocating a projected trajectory.
    fn check_states(&self, codes: PyReadonlyArray1<'_, i64>, original: bool) -> PyResult<()> {
        with_graph!(&self.0, g, {
            for &id in codes.as_slice()? {
                if id == -1 {
                    continue;
                }
                if original {
                    g.assignment(id).ok_or_else(|| PyKeyError::new_err(id))?;
                } else {
                    g.index(id)?;
                }
            }
            Ok(())
        })
    }

    fn project<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray1<'py, i64>,
        labels: Vec<String>,
    ) -> PyResult<transfer::Column<'py, i64>> {
        if !self.track_microstates() {
            return Err(PyValueError::new_err("Microstate tracking is disabled"));
        }
        with_graph!(&self.0, g, {
            let names = labels
                .into_iter()
                .map(|s| g.source_id(NodeRef::Label(s)))
                .collect::<PyResult<Vec<_>>>()?;
            let mut out = Vec::with_capacity(codes.as_array().len());
            for &code in codes.as_array() {
                let id = if code < -1 {
                    *names
                        .get((-2 - code) as usize)
                        .ok_or_else(|| PyValueError::new_err("Invalid label code"))?
                } else {
                    code
                };
                out.push(g.assignment(id).ok_or_else(|| PyKeyError::new_err(id))?);
            }
            Ok(out.into_pyarray(py))
        })
    }

    // Keep the PyO3 shared borrow for the whole transfer, including HDF5 calls
    // which release the GIL. A concurrent edit cannot invalidate the offsets.
    fn with_snapshot(&self, callback: &Bound<'_, PyAny>) -> PyResult<()> {
        callback.call0()?;
        Ok(())
    }

    #[getter]
    fn last_id(&self) -> i64 {
        with_graph!(&self.0, g, g.last.map_or(-1, |i| g.nodes[i].id))
    }

    fn export_nodes<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<transfer::NodeBlock<'py>> {
        with_graph!(&self.0, g, g.export_nodes(py, start, stop))
    }

    fn export_edges<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        skip: usize,
        length: usize,
    ) -> PyResult<(transfer::Column<'py, u64>, transfer::Column<'py, u64>)> {
        let (targets, weights) = with_graph!(
            &self.0,
            g,
            py.detach(|| g.export_edges(start, skip, length))
        )?;
        Ok((targets.into_pyarray(py), weights.into_pyarray(py)))
    }

    fn export_map<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<transfer::MapBlock<'py>> {
        with_graph!(&self.0, g, g.export_map(py, start, stop))
    }

    fn import_nodes(
        &mut self,
        ids: PyReadonlyArray1<'_, i64>,
        weights: PyReadonlyArray1<'_, u64>,
    ) -> PyResult<()> {
        with_graph!(
            &mut self.0,
            g,
            g.import_nodes(ids.as_slice()?, weights.as_slice()?)
        )
    }

    fn import_edges(
        &mut self,
        sources: PyReadonlyArray1<'_, u64>,
        targets: PyReadonlyArray1<'_, u64>,
        weights: PyReadonlyArray1<'_, u64>,
        strength: u64,
    ) -> PyResult<u64> {
        with_graph!(
            &mut self.0,
            g,
            g.import_edges(
                sources.as_slice()?,
                targets.as_slice()?,
                weights.as_slice()?,
                strength
            )
        )
    }

    fn import_labels(&mut self, pairs: Vec<(i64, String)>, source: bool) -> PyResult<()> {
        with_graph!(&mut self.0, g, g.import_labels(pairs, source))
    }

    fn import_map(
        &mut self,
        ids: PyReadonlyArray1<'_, i64>,
        targets: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<()> {
        with_graph!(
            &mut self.0,
            g,
            g.import_map(ids.as_slice()?, targets.as_slice()?)
        )
    }

    fn restore_history(&mut self, frames: u64, trajectories: u64, last: i64) -> PyResult<()> {
        with_graph!(&mut self.0, g, {
            g.last = if last == -1 {
                None
            } else {
                Some(g.index(last)?)
            };
            g.n_frames = frames;
            g.n_trajectories = trajectories;
            Ok(())
        })
    }

    #[getter]
    fn storage(&self) -> &'static str {
        match &self.0 {
            Storage::Standard(_) => "standard",
            Storage::Compact(_) => "compact",
            Storage::Large(_) => "large",
        }
    }

    fn to_storage(&self, py: Python<'_>, storage: &str) -> PyResult<Self> {
        if storage == self.storage() {
            return Ok(self.copy(py));
        }
        py.detach(|| {
            with_graph!(&self.0, graph, {
                Ok(Self(match storage {
                    "standard" => Storage::Standard(graph.converted()?),
                    "compact" => Storage::Compact(graph.converted()?),
                    "large" => Storage::Large(graph.converted()?),
                    _ => return Err(PyValueError::new_err("Unknown storage mode")),
                }))
            })
        })
    }

    #[getter]
    fn n_trajectories(&self) -> u64 {
        with_graph!(&self.0, graph, graph.n_trajectories)
    }

    #[getter]
    fn n_frames(&self) -> u64 {
        with_graph!(&self.0, graph, graph.n_frames)
    }

    #[getter]
    fn n_visits(&self) -> u64 {
        with_graph!(&self.0, graph, graph.n_visits)
    }

    #[getter]
    fn n_transitions(&self) -> u64 {
        with_graph!(&self.0, graph, graph.n_transitions)
    }

    #[getter]
    fn label_count(&self) -> usize {
        with_graph!(&self.0, graph, graph.labels.entries().count())
    }

    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_graph!(&self.0, graph, graph.labels.entries().into_py_dict(py))
    }

    fn get_id(&self, label: &str) -> PyResult<i64> {
        with_graph!(&self.0, graph, graph.get_id(label))
    }

    fn get_label(&self, node: NodeRef) -> PyResult<Option<String>> {
        with_graph!(&self.0, graph, {
            let id = graph.nodes[graph.node_index(node)?].id;
            Ok(graph.labels.label(id).map(str::to_owned))
        })
    }

    fn set_label(&mut self, node: NodeRef, label: &str) -> PyResult<()> {
        with_graph!(&mut self.0, graph, {
            let id = graph.nodes[graph.node_index(node)?].id;
            if graph.labels.id(label).is_none() {
                graph.freeze();
            }
            graph.labels.set(id, label).map_err(|owner| {
                PyValueError::new_err(format!("Label {label:?} already belongs to node {owner}"))
            })
        })
    }

    fn remove_label(&mut self, node: NodeRef) -> PyResult<()> {
        with_graph!(&mut self.0, graph, {
            let id = graph.nodes[graph.node_index(node)?].id;
            if graph.labels.label(id).is_some() {
                graph.freeze();
                graph.labels.remove(id);
            }
            Ok(())
        })
    }

    fn clear_labels(&mut self) {
        with_graph!(&mut self.0, graph, {
            if graph.labels.entries().next().is_some() {
                graph.freeze();
                graph.labels = labels::Labels::default();
            }
        })
    }

    fn add_visit(&mut self, i: NodeRef, weight: u64) -> PyResult<()> {
        with_graph!(&mut self.0, graph, {
            let i = i.resolve(graph)?;
            graph.check_visit(i, weight)?;
            let node = graph.ensure_node(i);
            graph.record_visit(node, weight);
            Ok(())
        })
    }

    fn add_transition(&mut self, i: NodeRef, j: NodeRef, weight: u64) -> PyResult<()> {
        with_graph!(&mut self.0, graph, {
            // An unknown target label must not leave a new source behind.
            let i = i.resolve(graph)?;
            let j = j.resolve(graph)?;
            graph.check_transition(i, j, weight)?;
            let source = graph.ensure_node(i);
            let target = graph.ensure_node(j);
            graph.record_transition(source, target, weight);
            Ok(())
        })
    }

    #[pyo3(signature = (trajectories, labels=Vec::new()))]
    fn add_trajectories(
        &mut self,
        py: Python<'_>,
        trajectories: Vec<Block<'_>>,
        labels: Vec<String>,
    ) -> PyResult<()> {
        with_graph!(
            &mut self.0,
            graph,
            graph.ingest(py, &trajectories, labels, false)
        )
    }

    #[pyo3(signature = (trajectory, labels=Vec::new()))]
    fn extend_trajectory(
        &mut self,
        py: Python<'_>,
        trajectory: Block<'_>,
        labels: Vec<String>,
    ) -> PyResult<()> {
        with_graph!(
            &mut self.0,
            graph,
            graph.ingest(py, &[trajectory], labels, true)
        )
    }

    fn copy(&self, py: Python<'_>) -> Self {
        py.detach(|| self.clone())
    }

    #[pyo3(signature = (groups, new_ids=None))]
    fn merge_groups(
        &mut self,
        py: Python<'_>,
        groups: Vec<NodeIds<'_>>,
        new_ids: Option<NodeIds<'_>>,
    ) -> PyResult<()> {
        with_graph!(&mut self.0, graph, {
            let groups = groups
                .into_iter()
                .map(|g| g.resolve(graph))
                .collect::<PyResult<Vec<_>>>()?;
            let new_ids = new_ids.map(|ids| ids.resolve(graph)).transpose()?;
            py.detach(|| graph.merge_groups(&groups, new_ids.as_deref()))
        })
    }

    #[pyo3(signature = (groups, new_ids=None))]
    fn grouped_counts(
        &self,
        py: Python<'_>,
        groups: Vec<NodeIds<'_>>,
        new_ids: Option<NodeIds<'_>>,
    ) -> PyResult<Self> {
        let (groups, new_ids) = with_graph!(&self.0, graph, {
            let groups: Vec<_> = groups
                .into_iter()
                .map(|group| group.resolve(graph))
                .collect::<PyResult<_>>()?;
            let new_ids = new_ids.map(|ids| ids.resolve(graph)).transpose()?;

            (groups, new_ids)
        });
        py.detach(|| {
            let ids = new_ids.as_deref();
            Ok(Self(match &self.0 {
                Storage::Standard(g) => Storage::Standard(g.grouped_counts(&groups, ids)?),
                Storage::Compact(g) => Storage::Compact(g.grouped_counts(&groups, ids)?),
                Storage::Large(g) => Storage::Large(g.grouped_counts(&groups, ids)?),
            }))
        })
    }

    fn remove_nodes(&mut self, py: Python<'_>, nodes: NodeIds<'_>) -> PyResult<()> {
        with_graph!(&mut self.0, graph, {
            let nodes = nodes.resolve(graph)?;
            py.detach(|| graph.remove(&nodes))
        })
    }

    #[pyo3(signature = (nodes=None))]
    fn heaviest_node(&self, py: Python<'_>, nodes: Option<NodeIds<'_>>) -> PyResult<Option<i64>> {
        with_graph!(&self.0, graph, {
            let nodes = nodes.map(|ids| ids.resolve(graph)).transpose()?;
            py.detach(|| {
                let mut best = None;
                graph.visit_selection(nodes.as_deref(), |entry| {
                    if best
                        .as_ref()
                        .is_none_or(|previous| rank(&entry) < rank(previous))
                    {
                        best = Some(entry);
                    }
                })?;
                Ok(best.map(|(id, _)| id))
            })
        })
    }

    #[pyo3(signature = (nodes=None))]
    fn nodes_by_weight(&self, py: Python<'_>, nodes: Option<NodeIds<'_>>) -> PyResult<Vec<i64>> {
        with_graph!(&self.0, graph, {
            let nodes = nodes.map(|ids| ids.resolve(graph)).transpose()?;
            py.detach(|| {
                let mut entries =
                    Vec::with_capacity(nodes.as_ref().map_or(graph.nodes.len(), Vec::len));
                graph.visit_selection(nodes.as_deref(), |entry| entries.push(entry))?;
                Ok(ordered_ids(entries))
            })
        })
    }

    fn ascent_candidates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let ids = with_graph!(&self.0, graph, py.detach(|| graph.ascent_candidates()));
        ids.into_pyarray(py)
    }

    fn heaviest_out_edge(
        &self,
        source: NodeRef,
        include_self: bool,
    ) -> PyResult<Option<(i64, u64)>> {
        with_graph!(&self.0, graph, {
            Ok(graph
                .outgoing_counts(graph.node_index(source)?, include_self)
                .min_by_key(rank))
        })
    }

    fn out_neighbors_by_weight(
        &self,
        py: Python<'_>,
        source: NodeRef,
        include_self: bool,
    ) -> PyResult<Vec<i64>> {
        with_graph!(&self.0, graph, {
            let index = graph.node_index(source)?;
            Ok(py.detach(|| ordered_ids(graph.outgoing_counts(index, include_self).collect())))
        })
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        with_graph!(&self.0, graph, graph.nodes.len())
    }

    #[getter]
    fn n_edges(&self) -> usize {
        with_graph!(&self.0, graph, graph.edges.len())
    }

    #[getter]
    fn original_ids(&self) -> Vec<i64> {
        with_graph!(&self.0, graph, graph.nodes.iter().map(|n| n.id).collect())
    }

    #[pyo3(signature = (nodes=None))]
    fn select_nodes<'py>(
        &self,
        py: Python<'py>,
        nodes: Option<NodeIds<'py>>,
    ) -> PyResult<transfer::Column<'py, u64>> {
        let values = with_graph!(&self.0, g, g.selected_weights(nodes))?;
        Ok(values.into_pyarray(py))
    }

    fn select_edges<'py>(
        &self,
        py: Python<'py>,
        sources: NodeIds<'py>,
        targets: NodeIds<'py>,
    ) -> PyResult<transfer::Column<'py, u64>> {
        let values = with_graph!(
            &self.0,
            g,
            g.pair_values(sources, targets, |_, weight| weight)
        )?;
        Ok(values.into_pyarray(py))
    }

    fn select_probabilities<'py>(
        &self,
        py: Python<'py>,
        sources: NodeIds<'py>,
        targets: NodeIds<'py>,
    ) -> PyResult<transfer::Column<'py, f64>> {
        let values = with_graph!(&self.0, g, g.pair_probabilities(sources, targets))?;
        Ok(values.into_pyarray(py))
    }

    fn node_block<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<query::Nodes<'py>> {
        let (ids, counts) = with_graph!(&self.0, g, py.detach(|| g.node_block(start, stop)))?;
        Ok((ids.into_pyarray(py), counts.into_pyarray(py)))
    }

    fn edge_block<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<query::Edges<'py>> {
        let (src, dst, counts) = with_graph!(&self.0, g, py.detach(|| g.edge_block(start, stop)))?;
        Ok((
            src.into_pyarray(py),
            dst.into_pyarray(py),
            counts.into_pyarray(py),
        ))
    }

    fn node_weight(&self, id: NodeRef) -> PyResult<u64> {
        with_graph!(
            &self.0,
            graph,
            Ok(graph.nodes[graph.node_index(id)?].weight)
        )
    }

    fn edge_weight(&self, source: NodeRef, target: NodeRef) -> PyResult<u64> {
        with_graph!(&self.0, graph, {
            Ok(graph
                .edge_index(graph.node_index(source)?, graph.node_index(target)?)
                .map_or(0, |i| graph.edges[i].weight.count()))
        })
    }

    #[getter]
    fn node_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_graph!(
            &self.0,
            graph,
            graph
                .nodes
                .iter()
                .map(|n| (n.id, n.weight))
                .into_py_dict(py)
        )
    }

    #[getter]
    fn edge_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_graph!(&self.0, graph, {
            graph
                .edges
                .iter()
                .map(|e| {
                    (
                        (
                            graph.nodes[e.source.position()].id,
                            graph.nodes[e.target.position()].id,
                        ),
                        e.weight,
                    )
                })
                .into_py_dict(py)
        })
    }

    #[getter]
    fn node_probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_graph!(&self.0, graph, {
            let probabilities = PyDict::new(py);
            if graph.n_visits > 0 {
                for node in &graph.nodes {
                    probabilities.set_item(node.id, node.weight as f64 / graph.n_visits as f64)?;
                }
            }
            Ok(probabilities)
        })
    }

    #[getter]
    fn transition_probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_graph!(&self.0, graph, {
            let probabilities = PyDict::new(py);
            for (row, node) in graph.nodes.iter().enumerate() {
                let strength = graph.outgoing_strength(row);
                if strength == 0 {
                    continue;
                }
                for &i in node.outgoing.iter() {
                    let edge = &graph.edges[i.position()];
                    let key = (node.id, graph.nodes[edge.target.position()].id);
                    probabilities.set_item(key, edge.weight.count() as f64 / strength as f64)?;
                }
            }
            Ok(probabilities)
        })
    }

    fn out_edges<'py>(&self, py: Python<'py>, id: NodeRef) -> PyResult<Bound<'py, PyDict>> {
        with_graph!(&self.0, graph, {
            graph
                .outgoing_counts(graph.node_index(id)?, true)
                .into_py_dict(py)
        })
    }

    #[getter]
    fn has_incoming_index(&self) -> bool {
        with_graph!(&self.0, graph, graph.incoming.get().is_some())
    }

    fn build_incoming_index(&self, py: Python<'_>) {
        with_graph!(&self.0, graph, graph.prepare_incoming(py))
    }

    fn drop_incoming_index(&mut self) {
        with_graph!(&mut self.0, graph, {
            graph.invalidate_incoming();
        })
    }

    fn in_edges<'py>(&self, py: Python<'py>, id: NodeRef) -> PyResult<Bound<'py, PyDict>> {
        with_graph!(&self.0, graph, {
            let target = graph.node_index(id)?;
            graph.prepare_incoming(py);
            graph
                .incoming_index()
                .row(target)
                .iter()
                .map(|&i| {
                    let edge = &graph.edges[i.position()];
                    (graph.nodes[edge.source.position()].id, edge.weight)
                })
                .into_py_dict(py)
        })
    }
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CountGraph>()
}
