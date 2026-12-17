//! Faces shared by adjacent hybrid regions (#1844).
//!
//! Two axis-aligned regions `A = [a₀, a₁)` and `B = [b₀, b₁)` share a face
//! along axis `n` when `a₁[n] = b₀[n]` and their cross-sections overlap on the
//! two tangential axes. The face lies between the last plane of the lower
//! region (`a₁[n] − 1`) and the first plane of the upper one (`b₀[n]`); the
//! coupled traces are those two planes restricted to the tangential overlap,
//! one sample per grid cell.

use crate::forward::hybrid::domain_decomposition::DomainRegion;
use kwavers_grid::Grid;
use leto::{Array3, ArrayView3, ArrayViewMut3};

/// Half-open index bounds `[start, end)` per axis.
type Bounds = [(usize, usize); 3];

/// Region bounds clipped to a field of shape `shape`.
fn clipped(region: &DomainRegion, shape: [usize; 3]) -> Bounds {
    let start = [region.start.0, region.start.1, region.start.2];
    let end = [region.end.0, region.end.1, region.end.2];
    std::array::from_fn(|axis| {
        let hi = end[axis].min(shape[axis]);
        (start[axis].min(hi), hi)
    })
}

/// The face between two adjacent regions, in grid indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SharedFace {
    /// Normal axis (0 = x, 1 = y, 2 = z).
    pub(super) axis: usize,
    /// Last plane of the lower region along `axis`.
    pub(super) lower_plane: usize,
    /// First plane of the upper region along `axis` (`lower_plane + 1`).
    pub(super) upper_plane: usize,
    /// Tangential overlap; the `axis` entry is unused.
    overlap: Bounds,
}

impl SharedFace {
    /// The face `a` and `b` share inside a field of shape `shape`, if any.
    ///
    /// Regions that touch only along an edge or a corner, overlap, or are
    /// separated by a gap share no face.
    pub(super) fn between(a: &DomainRegion, b: &DomainRegion, shape: [usize; 3]) -> Option<Self> {
        let (a, b) = (clipped(a, shape), clipped(b, shape));
        if a.iter().chain(&b).any(|&(lo, hi)| lo >= hi) {
            return None;
        }
        (0..3).find_map(|axis| {
            let (lower, upper) = if a[axis].1 == b[axis].0 {
                (a, b)
            } else if b[axis].1 == a[axis].0 {
                (b, a)
            } else {
                return None;
            };
            let mut overlap = [(0, 0); 3];
            for tangent in (0..3).filter(|&t| t != axis) {
                let lo = lower[tangent].0.max(upper[tangent].0);
                let hi = lower[tangent].1.min(upper[tangent].1);
                if lo >= hi {
                    return None;
                }
                overlap[tangent] = (lo, hi);
            }
            Some(Self {
                axis,
                lower_plane: lower[axis].1 - 1,
                upper_plane: upper[axis].0,
                overlap,
            })
        })
    }

    /// Bounds of the trace on `plane`.
    fn trace_bounds(&self, plane: usize) -> Bounds {
        let mut bounds = self.overlap;
        bounds[self.axis] = (plane, plane + 1);
        bounds
    }

    /// Shape of every trace of this face (unit extent along the normal).
    pub(super) fn trace_shape(&self) -> [usize; 3] {
        self.trace_bounds(0).map(|(lo, hi)| hi - lo)
    }

    /// The field on `plane` over the tangential overlap.
    pub(super) fn trace(&self, field: &ArrayView3<'_, f64>, plane: usize) -> Array3<f64> {
        let b = self.trace_bounds(plane);
        Array3::from_shape_fn(self.trace_shape(), |[i, j, k]| {
            field[[b[0].0 + i, b[1].0 + j, b[2].0 + k]]
        })
    }

    /// Overwrite `plane` over the tangential overlap with `data`.
    pub(super) fn write(
        &self,
        field: &mut ArrayViewMut3<'_, f64>,
        plane: usize,
        data: &Array3<f64>,
    ) {
        let b = self.trace_bounds(plane);
        let [ni, nj, nk] = self.trace_shape();
        for i in 0..ni {
            for j in 0..nj {
                for k in 0..nk {
                    field[[b[0].0 + i, b[1].0 + j, b[2].0 + k]] = data[[i, j, k]];
                }
            }
        }
    }

    /// Physical coordinates of the cells of the trace on `plane`, in the
    /// row-major order the interpolation schemes store targets in.
    pub(super) fn coordinates(&self, grid: &Grid, plane: usize) -> Vec<(f64, f64, f64)> {
        let b = self.trace_bounds(plane);
        let mut coords = Vec::with_capacity(self.trace_shape().iter().product());
        for i in b[0].0..b[0].1 {
            for j in b[1].0..b[1].1 {
                for k in b[2].0..b[2].1 {
                    coords.push(grid.indices_to_coordinates(i, j, k));
                }
            }
        }
        coords
    }
}
