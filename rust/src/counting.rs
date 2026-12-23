use crate::graph::Graph;
use crate::storage::{EdgeWeight, Slot};

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    pub fn start_trajectory(&mut self) {
        self.last = None;
        self.n_trajectories += 1;
    }

    pub fn append_frames(&mut self, states: &[i64]) {
        // A run contributes its boundary hop and one loop per remaining frame.
        // The saved endpoint handles runs split across chunk boundaries.
        for run in states.chunk_by(|a, b| a == b) {
            let id = run[0];
            if id == -1 {
                self.last = None;
                continue;
            }
            let count = run.len() as u64;
            self.n_frames += count;
            let current = self.ensure_node(id);
            if let Some(source) = self.last {
                self.record_transition(source, current, 1);
            }
            if count > 1 {
                self.record_transition(current, current, count - 1);
            }
            self.last = Some(current);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_continuous_chunks_share_a_predecessor() {
        let mut graph = Graph::<u32, u64>::default();
        graph.start_trajectory();
        graph.append_frames(&[9, 9]);
        graph.append_frames(&[4, -1]);
        graph.append_frames(&[9]);
        graph.start_trajectory();
        graph.append_frames(&[4, 3]);
        assert_eq!(
            (graph.n_frames, graph.n_transitions, graph.edges.len()),
            (6, 3, 3)
        );
        assert_eq!(graph.n_visits, 3);
        assert_eq!(graph.nodes[0].weight, 2);
        assert_eq!(graph.nodes[1].weight, 1);
        assert_eq!(graph.nodes[2].weight, 0);
        assert_eq!(&*graph.nodes[0].outgoing, &[0, 1]);
        assert_eq!(graph.incoming_index().row(1), [1]);
        assert_eq!(graph.incoming_index().row(2), [2]);
        assert!(graph.nodes[2].outgoing.is_empty());
    }

    #[test]
    fn weighted_updates_share_counts_with_trajectory_input() {
        let mut graph = Graph::<u32, u64>::default();
        graph.start_trajectory();
        graph.append_frames(&[7, 9]);
        let source = graph.ensure_node(7);
        let target = graph.ensure_node(9);
        graph.record_transition(source, target, 5);
        graph.record_visit(target, 2);
        graph.record_transition(target, target, 3);
        assert_eq!(
            (graph.n_frames, graph.n_visits, graph.n_transitions),
            (2, 11, 9)
        );
        assert_eq!(graph.nodes[source].weight, 6);
        assert_eq!(graph.nodes[target].weight, 5);
        assert_eq!(graph.edges[0].weight, 6);
        assert_eq!(graph.edges[1].weight, 3);
    }

    #[test]
    fn shared_edges_survive_growth_and_repeated_observations() {
        let mut graph = Graph::<u32, u64>::default();
        graph.start_trajectory();
        graph.append_frames(&[7, 7]);
        for id in 100..10_100 {
            graph.append_frames(&[id, 7]);
        }
        graph.append_frames(&[7, 100]);
        assert_eq!(graph.nodes.len(), 10_001);
        assert_eq!(graph.edges.len(), 20_001);
        let incoming = graph.incoming_index();
        assert_eq!(incoming.row(0).len(), 10_001);
        assert_eq!(graph.nodes[0].outgoing.len(), 10_001);
        assert_eq!(graph.edges[incoming.row(0)[0] as usize].weight, 2);
        assert_eq!(graph.edges[incoming.row(1)[0] as usize].weight, 2);
        for (idx, edge) in graph.edges.iter().enumerate() {
            assert_eq!(
                graph.edge_index(edge.source as usize, edge.target as usize),
                Some(idx)
            );
        }
    }
}
