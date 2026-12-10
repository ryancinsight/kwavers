//! Integer grid-index arithmetic for the 3-D nonlinear solver.
//!
//! Extracted from `types` so that geometry concerns are isolated from
//! the configuration and result types that live in that file.  All
//! consumers that previously imported these items via `super::types`
//! continue to do so — `types` re-exports them unchanged.

use gaia_cartesian::{Centered, Grid};

pub(crate) type VolumeGeometry = Grid<f64, 3, Centered>;

/// Integer 3-D grid-cell address on a uniform cubic lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GridIndex {
    pub x: usize,
    pub y: usize,
    pub z: usize,
}

/// Row-major flat index: `(x * n + y) * n + z`.
///
/// Inverse: [`grid_index`](crate::therapy::theranostic_guidance::nonlinear3d::cavitation)
/// in `cavitation.rs`.
#[must_use]
pub(crate) fn flat_index(idx: GridIndex, n: usize) -> usize {
    (idx.x * n + idx.y) * n + idx.z
}
