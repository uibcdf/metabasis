//! Optional one-to-one names for public IDs. Node compaction leaves IDs stable.

use crate::id_map::IdMap;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Default)]
struct Index {
    by_id: HashMap<i64, Arc<str>>,
    by_label: HashMap<Arc<str>, i64>,
    next_id: i64,
}

/// One optional pointer per network. Both directions share the UTF-8 bytes.
#[derive(Clone, Default)]
pub struct Labels(Option<Box<Index>>);

impl Labels {
    pub fn id(&self, label: &str) -> Option<i64> {
        self.0.as_ref()?.by_label.get(label).copied()
    }

    pub fn label(&self, id: i64) -> Option<&str> {
        self.0.as_ref()?.by_id.get(&id).map(AsRef::as_ref)
    }

    pub fn entries(&self) -> impl Iterator<Item = (i64, &str)> {
        self.0
            .iter()
            .flat_map(|index| index.by_id.iter().map(|(&id, label)| (id, label.as_ref())))
    }

    /// A conflict reports the current owner before changing either direction.
    pub fn set(&mut self, id: i64, label: &str) -> Result<(), i64> {
        if let Some(owner) = self.id(label) {
            return if owner == id { Ok(()) } else { Err(owner) };
        }
        let index = self.0.get_or_insert_default();
        let name = Arc::<str>::from(label);
        if let Some(old) = index.by_id.insert(id, name.clone()) {
            index.by_label.remove(&old);
        }
        index.by_label.insert(name, id);
        Ok(())
    }

    /// Resolve a batch dictionary in first-observation order. Explicit IDs
    /// in later rows must not collide with automatically assigned IDs.
    pub fn trajectory_ids(
        &mut self,
        names: Vec<String>,
        nodes: &IdMap,
        reserved: &HashSet<i64>,
    ) -> Vec<i64> {
        let index = self.0.get_or_insert_default();
        names
            .into_iter()
            .map(|name| {
                if let Some(&id) = index.by_label.get(name.as_str()) {
                    return id;
                }
                while nodes.contains_key(&index.next_id) || reserved.contains(&index.next_id) {
                    index.next_id += 1;
                }
                let id = index.next_id;
                index.next_id += 1;
                let label = Arc::<str>::from(name);
                index.by_id.insert(id, label.clone());
                index.by_label.insert(label, id);
                id
            })
            .collect()
    }

    pub fn remove(&mut self, id: i64) {
        if let Some(index) = &mut self.0 {
            if let Some(old) = index.by_id.remove(&id) {
                index.by_label.remove(&old);
                self.trim();
            }
        }
    }

    pub fn retain(&mut self, nodes: &IdMap) {
        let Some(index) = &mut self.0 else { return };
        // A topology edit may have freed low IDs.
        index.next_id = 0;
        index.by_id.retain(|id, name| {
            if nodes.contains_key(id) {
                return true;
            }
            index.by_label.remove(name);
            false
        });
        self.trim();
    }

    fn trim(&mut self) {
        let Some(index) = &mut self.0 else { return };
        if index.by_id.is_empty() {
            self.0 = None;
        } else if index.by_id.capacity() > 2 * index.by_id.len() {
            index.by_id.shrink_to_fit();
            index.by_label.shrink_to_fit();
        }
    }

    pub fn copy_for(&self, nodes: &IdMap) -> Self {
        let mut result = Self::default();
        if let Some(index) = &self.0 {
            for (&id, name) in &index.by_id {
                if nodes.contains_key(&id) {
                    let out = result.0.get_or_insert_default();
                    out.by_id.insert(id, name.clone());
                    out.by_label.insert(name.clone(), id);
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_share_one_string_and_release_the_index() {
        let mut labels = Labels::default();
        assert!(labels.0.is_none());
        labels.set(30, "open").unwrap();
        let index = labels.0.as_ref().unwrap();
        let (key, _) = index.by_label.get_key_value("open").unwrap();
        assert!(Arc::ptr_eq(key, &index.by_id[&30]));
        assert_eq!(labels.set(7, "open"), Err(30));
        labels.remove(30);
        assert!(labels.0.is_none());
    }
}
