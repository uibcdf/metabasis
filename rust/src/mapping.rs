//! Source states stay independent of public IDs reused after an edit.
use crate::graph::{Graph, RowIndex};
use crate::id_map::IdMap;
use crate::labels::Labels;
use crate::storage::{EdgeWeight, Slot};
use std::sync::OnceLock;

pub const GAP: usize = usize::MAX;

#[derive(Clone, Default)]
pub struct Catalogue {
    pub ids: Vec<i64>,
    pub indices: IdMap,
    pub labels: Labels,
    pub rows: Vec<usize>,
    pub members: OnceLock<RowIndex<i64>>,
}

impl Catalogue {
    pub fn members(&self, n: usize) -> &RowIndex<i64> {
        self.members.get_or_init(|| {
            let pairs = self
                .rows
                .iter()
                .copied()
                .zip(self.ids.iter().copied())
                .filter(|&(r, _)| r != GAP);
            let mut index = RowIndex::build(n, pairs);
            index.sort_rows();
            index
        })
    }
}

#[derive(Clone, Default)]
pub enum Tracking {
    #[default]
    Off,
    Identity,
    Frozen(Box<Catalogue>),
}

impl Tracking {
    pub fn remap(&mut self, mapping: &[usize], removed: usize) {
        if let Self::Frozen(source) = self {
            source.members.take();
            for row in &mut source.rows {
                if *row != GAP {
                    let next = mapping[*row];
                    *row = if next == removed { GAP } else { next };
                }
            }
        }
    }
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    pub fn freeze(&mut self) {
        if matches!(self.tracking, Tracking::Identity) {
            self.tracking = self.frozen_snapshot();
        }
    }

    pub fn frozen_snapshot(&self) -> Tracking {
        match &self.tracking {
            Tracking::Identity => Tracking::Frozen(Box::new(Catalogue {
                ids: self.nodes.iter().map(|n| n.id).collect(),
                indices: self.indices.clone(),
                labels: self.labels.clone(),
                rows: (0..self.nodes.len()).collect(),
                members: OnceLock::new(),
            })),
            Tracking::Frozen(source) => Tracking::Frozen(Box::new(Catalogue {
                ids: source.ids.clone(),
                indices: source.indices.clone(),
                labels: source.labels.clone(),
                rows: source.rows.clone(),
                members: OnceLock::new(),
            })),
            other => other.clone(),
        }
    }

    pub fn source_labels(&self) -> &Labels {
        match &self.tracking {
            Tracking::Frozen(source) => &source.labels,
            _ => &self.labels,
        }
    }

    pub fn assignment(&self, id: i64) -> Option<i64> {
        if id == -1 {
            return Some(-1);
        }
        match &self.tracking {
            Tracking::Off => None,
            Tracking::Identity => self.indices.contains_key(&id).then_some(id),
            Tracking::Frozen(source) => {
                let row = source.rows[*source.indices.get(&id)?];
                Some(if row == GAP { -1 } else { self.nodes[row].id })
            }
        }
    }
}
