//! Standalone timing kernels. run.py supplies temporary variants of graph.rs.
#[allow(dead_code)]
mod adjacency;
#[allow(dead_code)]
mod counting;
mod graph;
#[allow(dead_code)]
mod id_map;
#[allow(dead_code)]
mod labels;
#[allow(dead_code)]
mod mapping;

#[allow(dead_code)]
mod storage;

use storage::EdgeWeight;
#[cfg(wide)]
type Index = u64;
#[cfg(not(wide))]
type Index = u32;
#[cfg(compact_counts)]
type Weight = u32;
#[cfg(not(compact_counts))]
type Weight = u64;
type CountGraph = graph::Graph<Index, Weight>;
use std::{fs, hint::black_box, mem::size_of, time::Instant};

fn rss_kib() -> usize {
    fs::read_to_string("/proc/self/smaps_rollup")
        .unwrap()
        .lines()
        .find(|s| s.starts_with("Rss:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}

// Deterministic workload generation, outside all timers.
struct Rng(u64);
impl Rng {
    fn draw(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as usize % n
    }
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<_> = (0..n).collect();
        for i in (1..n).rev() {
            p.swap(i, self.draw(i + 1));
        }
        p
    }
}

// One continuous, open trajectory. Long stays exercise repeated updates.
// Jumps and finite sampling give asymmetric counts and missing reverse edges.
fn walk() -> (usize, Vec<i64>) {
    const SIDE: usize = 512;
    const N: usize = SIDE * SIDE;
    let mut seen = vec![false; N];
    let mut rng = Rng(913);
    let mut i = 0;
    let mut frames = Vec::with_capacity(10_000_001);
    for _ in 0..10_000_001 {
        seen[i] = true;
        frames.push(i as i64);
        i = match rng.draw(256) {
            0 => rng.draw(N),
            1..=16 => i / SIDE * SIDE + (i + 1) % SIDE,
            17..=32 => i / SIDE * SIDE + (i + SIDE - 1) % SIDE,
            33..=48 => (i + SIDE) % N,
            49..=64 => (i + N - SIDE) % N,
            _ => i,
        };
    }
    (seen.into_iter().filter(|&v| v).count(), frames)
}

// Each excursion i -> j -> i gives reciprocal counts. The shuffled
// version only changes the order in which entire segments arrive.
fn input(case: &str) -> (usize, Vec<i64>) {
    let side = match case {
        "walk" => return walk(),
        "degree24" | "degree32" => {
            let n = 65_536;
            let k = if case == "degree24" { 12 } else { 16 };
            let mut frames = Vec::with_capacity(12 * n * k);
            let mut rng = Rng(613);
            for _ in 0..3 {
                for pair in rng.permutation(n * k) {
                    let i = pair / k;
                    let j = (i + 1 + pair % k) % n;
                    frames.extend([i as i64, j as i64, i as i64, -1]);
                }
            }
            return (n, frames);
        }
        "ring" => {
            let n = 1_000_000;
            let frames = (0..n)
                .flat_map(|i| [i as i64, i as i64, ((i + 1) % n) as i64, -1])
                .collect();
            return (n, frames);
        }
        "small" => 128,
        "hubs" => 320,
        "grid" | "shuffled" => 1000,
        _ => panic!("unknown case"),
    };
    let n = side * side;
    let order = if case == "shuffled" {
        Rng(452).permutation(n)
    } else {
        (0..n).collect()
    };
    let mut frames = Vec::new();
    for i in order {
        let mut rng = Rng((i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
        frames.extend(std::iter::repeat_n(i as i64, 2 + rng.draw(5)));
        let k = if case == "hubs" { 10 } else { 2 };
        for d in 0..k {
            let j = match d {
                0 => (i / side) * side + (i + 1) % side,
                1 => (i + side) % n,
                2 | 3 => rng.draw(64),
                _ => rng.draw(n),
            };
            for _ in 0..1 + rng.draw(3) {
                frames.extend([j as i64, i as i64]);
            }
        }
        frames.push(-1);
    }
    (n, frames)
}

impl CountGraph {
    #[inline]
    fn weight(&self, i: usize) -> u64 {
        #[cfg(inline)]
        {
            self.nodes[i].weight
        }
        #[cfg(vector)]
        {
            self.weights[i]
        }
        #[cfg(derived)]
        {
            self.nodes[i]
                .outgoing
                .iter()
                .map(|&e| self.edges[e as usize].weight.count())
                .sum::<u64>()
                + self.extra(i)
        }
    }

    #[cfg(derived)]
    #[inline]
    fn extra(&self, i: usize) -> u64 {
        if self.visits.is_empty() {
            0
        } else {
            self.visits.get(&i).copied().unwrap_or(0)
        }
    }

    // One complete sweep of the first SSD candidate. The derived layout
    // accumulates the source strength during the maximum search itself.
    #[inline]
    fn candidate(&self, i: usize) -> usize {
        let mut best = 0;
        let mut target = i;
        #[cfg(derived)]
        let mut source = self.extra(i);
        for &e in self.nodes[i].outgoing.iter() {
            let edge = &self.edges[e as usize];
            #[cfg(derived)]
            {
                source += edge.weight;
            }
            let dest = edge.target as usize;
            if dest != i
                && (edge.weight > best
                    || (edge.weight == best && self.nodes[dest].id < self.nodes[target].id))
            {
                best = edge.weight;
                target = dest;
            }
        }
        #[cfg(not(derived))]
        let source = self.weight(i);
        if self.weight(target) > source {
            target
        } else {
            i
        }
    }

    fn incoming_scan(&self, i: usize) -> u64 {
        self.edges
            .iter()
            .filter(|e| e.target as usize == i)
            .map(|e| e.weight.count())
            .sum()
    }

    fn incoming_sum(&self, list: &[Index]) -> u64 {
        list.iter()
            .map(|&e| self.edges[e as usize].weight.count())
            .sum()
    }
}

fn time<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let start = Instant::now();
    let result = black_box(f());
    (start.elapsed().as_secs_f64() * 1000., result)
}

// One fresh process per trial. Batch small sweeps to keep clock overhead low.
fn sweep(n: usize, mut f: impl FnMut() -> u64) -> (f64, u64) {
    let repeats = if n < 50_000 { 12 } else { 1 };
    let (ms, value) = time(|| {
        let mut value = 0;
        for _ in 0..repeats {
            value = black_box(f());
        }
        value
    });
    (ms / repeats as f64, value)
}

fn report(name: &str, value: f64) {
    print!(" {name}={value:.6}");
}

fn main() {
    let case = std::env::args().nth(1).unwrap();
    let (n, frames) = input(&case);
    let order = Rng(301).permutation(n);
    let rss0 = rss_kib();
    let (build, mut g) = time(|| {
        let mut graph = CountGraph::default();
        graph.start_trajectory();
        #[cfg(framewise)]
        for &id in black_box(&frames) {
            if id == -1 {
                graph.last = None;
                continue;
            }
            graph.n_frames += 1;
            let current = graph.ensure_node(id);
            if let Some(source) = graph.last {
                graph.record_transition(source, current, 1);
            }
            graph.last = Some(current);
        }
        #[cfg(not(framewise))]
        graph.append_frames(black_box(&frames));
        graph
    });
    let kib = rss_kib().saturating_sub(rss0);
    black_box(&frames);
    assert_eq!(g.nodes.len(), n);
    assert!(g.labels.entries().next().is_none());
    let skipped = match case.as_str() {
        "walk" => 1,
        "degree24" | "degree32" => frames.len() / 2,
        _ => 2 * n,
    };
    assert_eq!(g.n_transitions as usize, frames.len() - skipped);
    print!(
        "nodes={n} edges={} hops={} node_bytes={} edge_bytes={} graph_kib={kib}",
        g.edges.len(),
        g.n_transitions,
        size_of::<graph::Node<Index>>(),
        size_of::<graph::Edge<Index, Weight>>()
    );
    report("build_ms", build);

    let (ms, total) = sweep(n, || (0..n).map(|i| g.weight(i)).sum());
    assert_eq!(total, g.n_visits);
    report("sum_ms", ms);
    let (ms, total) = sweep(n, || order.iter().map(|&i| g.weight(i)).sum());
    assert_eq!(total, g.n_visits);
    report("random_ms", ms);
    let (ms, a) = sweep(n, || (0..n).map(|i| g.candidate(i) as u64).sum());
    report("ssd_ms", ms);
    let (ms, b) = sweep(n, || order.iter().map(|&i| g.candidate(i) as u64).sum());
    report("ssd_random_ms", ms);
    assert_eq!(a, b);

    #[cfg(lookup)]
    {
        let pairs: Vec<_> = Rng(710)
            .permutation(g.edges.len())
            .into_iter()
            .map(|i| {
                let e = g.edges[i];
                (e.source as usize, e.target as usize)
            })
            .collect();
        let (ms, total) = time(|| {
            pairs
                .iter()
                .map(|&(i, j)| g.edges[g.edge_index(i, j).unwrap()].weight)
                .sum::<u64>()
        });
        assert_eq!(total, g.n_transitions);
        report("lookup_ms", ms);
    }

    // Full traversal by target including the read of every incoming weight.
    #[cfg(eager)]
    {
        let (ms, total) = sweep(n, || {
            g.nodes.iter().map(|v| g.incoming_sum(&v.incoming)).sum()
        });
        assert_eq!(total, g.n_transitions);
        report("eager_ms", ms);
    }
    #[cfg(not(eager))]
    report("eager_ms", 0.);
    // Time the optional reverse index after all outgoing sweeps.
    if !cfg!(eager) {
        let (ms, index) = time(|| g.incoming_index());
        report("index_ms", ms);
        report(
            "index_kib",
            ((n + 1) * size_of::<usize>() + g.edges.len() * size_of::<Index>()) as f64 / 1024.,
        );
        let incoming = |i: usize| g.incoming_sum(index.row(i));
        let (ms, total) = sweep(n, || (0..n).map(incoming).sum());
        assert_eq!(total, g.n_transitions);
        report("lazy_ms", ms);
        let (ms, slow) = time(|| {
            order[..5]
                .iter()
                .map(|&i| g.incoming_scan(black_box(i)))
                .sum::<u64>()
        });
        assert_eq!(slow, order[..5].iter().copied().map(incoming).sum::<u64>());
        report("scan_ms", ms / 5.);
        for i in 0..n {
            let row = index.row(i);
            assert!(row
                .iter()
                .all(|&e| g.edges[e as usize].target as usize == i));
            assert!(row.windows(2).all(|pair| pair[0] < pair[1]));
            if case != "walk" {
                assert_eq!(incoming(i), g.weight(i));
            }
        }
    } else {
        for key in ["index_ms", "index_kib", "lazy_ms", "scan_ms"] {
            report(key, 0.);
        }
    }
    // Measure a temporary materialization separately from the fused sweep.
    if cfg!(derived) {
        let (ms, weights) = time(|| (0..n).map(|i| g.weight(i)).collect::<Vec<_>>());
        assert_eq!(weights.iter().sum::<u64>(), g.n_visits);
        report("materialize_ms", ms);
    } else {
        report("materialize_ms", 0.);
    }
    // Compare full assignments, counts and edge content across variants.
    let mut digest = 0_u64;
    for (i, node) in g.nodes.iter().enumerate() {
        assert_eq!(g.weight(i), g.incoming_sum(&node.outgoing));
        #[cfg(eager)]
        {
            assert!(node
                .incoming
                .iter()
                .all(|&e| g.edges[e as usize].target as usize == i));
            if case != "walk" {
                assert_eq!(g.weight(i), g.incoming_sum(&node.incoming));
            }
        }
        for x in [node.id as u64, g.weight(i), g.candidate(i) as u64] {
            digest = digest.rotate_left(9).wrapping_add(x);
        }
    }
    for edge in &g.edges {
        for x in [edge.source as u64, edge.target as u64, edge.weight.count()] {
            digest = digest.rotate_left(11).wrapping_add(x);
        }
    }
    print!(" checksum={digest}");
    // Exercise the same independent visits in each layout. A dense or sparse
    // explicit visit set must still give exact weights in the derived layout.
    let base_kib = rss_kib();
    for &pct in &[1, 100] {
        let start = if pct == 1 { 0 } else { n / 100 };
        for &i in &order[start..n * pct / 100] {
            g.record_visit(i, 3);
        }
        let (ms, total) = sweep(n, || (0..n).map(|i| g.weight(i)).sum());
        assert_eq!(total, g.n_transitions + (n * pct / 100) as u64 * 3);
        report(&format!("sum_{pct}_ms"), ms);
        print!(" extra_{pct}_kib={}", rss_kib().saturating_sub(base_kib));
        #[cfg(derived)]
        print!(" visits_{pct}_capacity={}", g.visits.capacity());
        #[cfg(not(derived))]
        print!(" visits_{pct}_capacity=0");
    }
    println!();
}
