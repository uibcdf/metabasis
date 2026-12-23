//! Borrow one array at a time, even if many rows share a NumPy base.
//! Only a bounded buffer of native integers crosses the GIL boundary.

use crate::graph::Graph;
use crate::storage::{EdgeWeight, Slot};
use numpy::ndarray::{ArrayView2, Axis};
use numpy::{PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;

const CHUNK: usize = 65_536;

#[derive(FromPyObject)]
pub(crate) enum Block<'py> {
    #[pyo3(transparent)]
    I64(Bound<'py, PyArray2<i64>>),
    #[pyo3(transparent)]
    I32(Bound<'py, PyArray2<i32>>),
    #[pyo3(transparent)]
    U32(Bound<'py, PyArray2<u32>>),
}

impl Block<'_> {
    pub fn shape(&self) -> (usize, usize) {
        let shape = match self {
            Self::I64(a) => a.shape(),
            Self::I32(a) => a.shape(),
            Self::U32(a) => a.shape(),
        };
        (shape[0], shape[1])
    }

    // Validation only needs a scan for labels or counts near a limit.
    pub fn scan(&self, visit: &mut impl FnMut(i64) -> PyResult<()>) -> PyResult<()> {
        fn scan_rows<T: Copy + Into<i64>>(
            states: ArrayView2<'_, T>,
            visit: &mut impl FnMut(i64) -> PyResult<()>,
        ) -> PyResult<()> {
            for row in states.rows() {
                for &id in row {
                    visit(id.into())?;
                }
                visit(-1)?;
            }
            Ok(())
        }
        match self {
            Self::I64(a) => scan_rows(a.try_readonly()?.as_array(), visit),
            Self::I32(a) => scan_rows(a.try_readonly()?.as_array(), visit),
            Self::U32(a) => scan_rows(a.try_readonly()?.as_array(), visit),
        }
    }
}

impl<I: Slot, W: EdgeWeight> Graph<I, W> {
    pub fn ingest(
        &mut self,
        py: Python<'_>,
        blocks: &[Block<'_>],
        names: Vec<String>,
        continuing: bool,
    ) -> PyResult<()> {
        let (frames, reserved) = self.check_batch(blocks, &names, continuing)?;
        let labels = if names.is_empty() {
            Vec::new()
        } else {
            self.labels.trajectory_ids(names, &self.indices, &reserved)
        };
        let mut buffer = Vec::with_capacity(frames.min(CHUNK as u64) as usize);
        if continuing && self.n_trajectories == 0 {
            self.start_trajectory();
        }
        for block in blocks {
            match block {
                Block::I64(a) => self.count_rows(
                    py,
                    a.try_readonly()?.as_array(),
                    &labels,
                    continuing,
                    &mut buffer,
                ),
                Block::I32(a) => self.count_rows(
                    py,
                    a.try_readonly()?.as_array(),
                    &labels,
                    continuing,
                    &mut buffer,
                ),
                Block::U32(a) => self.count_rows(
                    py,
                    a.try_readonly()?.as_array(),
                    &labels,
                    continuing,
                    &mut buffer,
                ),
            }
        }
        Ok(())
    }

    fn count_rows<T: Copy + Into<i64>>(
        &mut self,
        py: Python<'_>,
        states: ArrayView2<'_, T>,
        labels: &[i64],
        continuing: bool,
        buffer: &mut Vec<i64>,
    ) {
        let columns = states.ncols();
        if columns <= CHUNK {
            // Batch many short independent trajectories into one native call.
            for block in states.axis_chunks_iter(Axis(0), CHUNK / columns) {
                buffer.clear();
                buffer.extend(block.iter().copied().map(Into::into));
                py.detach(|| {
                    resolve_labels(buffer, labels);
                    for row in buffer.chunks_exact(columns) {
                        if !continuing {
                            self.start_trajectory();
                        }
                        self.append_frames(row);
                    }
                });
            }
        } else {
            for row in states.rows() {
                if !continuing {
                    self.start_trajectory();
                }
                for chunk in row.axis_chunks_iter(Axis(0), CHUNK) {
                    buffer.clear();
                    buffer.extend(chunk.iter().copied().map(Into::into));
                    py.detach(|| {
                        resolve_labels(buffer, labels);
                        self.append_frames(buffer);
                    });
                }
            }
        }
    }
}

fn resolve_labels(buffer: &mut [i64], labels: &[i64]) {
    if !labels.is_empty() {
        for id in buffer {
            if *id < -1 {
                *id = labels[(id.unsigned_abs() - 2) as usize];
            }
        }
    }
}
