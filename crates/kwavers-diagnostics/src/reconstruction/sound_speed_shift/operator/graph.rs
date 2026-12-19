//! Active-support indexing; the graph Laplacian is the shared [`ActiveGrid`] one.

use kwavers_solver::inverse::same_aperture::ActiveGrid;

use super::SoundSpeedShiftOperator;

impl SoundSpeedShiftOperator {
    /// The active-pixel graph Laplacian, shared with the same-aperture
    /// solver's [`ActiveGrid`] (one kwavers-math grid graph, kwavers#1926).
    pub(in crate::reconstruction::sound_speed_shift) fn graph_laplacian_into(
        &self,
        values: &[f64],
        out: &mut [f64],
    ) {
        self.active.graph_laplacian_into(values, out);
    }
}

pub(super) fn active_lookup(active: &ActiveGrid, shape: (usize, usize)) -> Vec<Option<usize>> {
    let (nx, ny) = shape;
    let mut lookup = vec![None; nx * ny];
    for (active_idx, (ix, iy)) in active.indices.iter().enumerate() {
        lookup[linear_index(*ix, *iy, ny)] = Some(active_idx);
    }
    lookup
}

const fn linear_index(ix: usize, iy: usize, ny: usize) -> usize {
    ix * ny + iy
}
