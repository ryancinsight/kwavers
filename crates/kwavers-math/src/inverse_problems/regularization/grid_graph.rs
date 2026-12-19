//! The forward-difference graph of a row-major grid — the one operator `D`
//! behind the smoothness penalty, smoothed TV and the TV proximal operator
//! (kwavers#1926).
//!
//! # Operator
//!
//! A stencil of directions `δ_d` (integer offsets) with scales `s_d` defines
//!
//! ```text
//! (D_d m)_c = s_d · (m_{c+δ_d} − m_c),        s_d = 1 / |δ_d ⊙ h|,
//! ```
//!
//! on every edge `(c, c + δ_d)` inside the grid (none across the boundary,
//! the discrete Neumann condition of Chambolle 2004, *J. Math. Imaging Vis.*
//! 20, eq. 2.1). With the physical spacing `h` (metres), `D_d m` is the
//! directional derivative of `m` in units of `m` per metre, so penalties
//! built on `D` do not change strength with the resolution and are isotropic
//! when the spacing is not. [`GridGraph::unit`] takes `h = 1`: differences in
//! grid-index units, for callers whose weights are per voxel (an image prox,
//! a relaxation step).
//!
//! The axis stencil `δ_α = e_α` gives the Cartesian gradient; the face
//! diagonals `e_a ± e_b` added by [`GridGraph::with_face_diagonals`] give the
//! four-direction TV of Zhang et al. 2023 (PMC10745410) in every coordinate
//! plane. A frozen mask removes every edge that touches a frozen voxel, so a
//! penalty on the graph couples only free voxels (Chung 1997, *Spectral Graph
//! Theory*, §1.2).

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{ArrayView, ArrayViewMut};

/// Stencil directions a graph can hold: forward edges use bits `0..15`,
/// backward edges bits `16..31`, and bit 31 marks a frozen voxel.
pub(super) const MAX_DIRECTIONS: usize = 15;
pub(super) const BACKWARD_SHIFT: u32 = 16;
const FROZEN_BIT: u32 = 1 << 31;
pub(super) const FORWARD_MASK: u32 = (1 << MAX_DIRECTIONS) - 1;

/// One stencil direction of a [`GridGraph`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Direction<const N: usize> {
    pub(super) offset: [isize; N],
    /// Flat (row-major) offset of `offset`.
    pub(super) flat: isize,
    /// `s_d = 1/|offset ⊙ h|`.
    pub(super) scale: f64,
}

/// The forward-difference graph of a row-major grid of rank `N`: strides,
/// a stencil of directions with physical scales, and per-voxel forward and
/// backward edge bits that a frozen mask prunes (see the module docs).
///
/// Build it once per grid, spacing and mask; the smoothness, TV and TV-prox
/// kernels all read it.
#[derive(Debug, Clone)]
pub struct GridGraph<const N: usize> {
    shape: [usize; N],
    strides: [usize; N],
    spacing: [f64; N],
    directions: Vec<Direction<N>>,
    edges: Vec<u32>,
}

impl<const N: usize> GridGraph<N> {
    /// The axis-stencil graph of a row-major grid of `shape` (last axis
    /// fastest) with physical `spacing` (metres per cell along each axis):
    /// `(D_α m)_c = (m_{c+e_α} − m_c)/h_α`.
    ///
    /// # Errors
    /// Returns `Err` if a spacing is not finite and positive, `N` exceeds the
    /// 15 directions a graph holds, or the voxel count overflows `usize`.
    pub fn new(shape: [usize; N], spacing: [f64; N]) -> KwaversResult<Self> {
        validate_spacing(spacing)?;
        if N > MAX_DIRECTIONS {
            return Err(KwaversError::InvalidInput(format!(
                "grid graph holds at most {MAX_DIRECTIONS} axes, got {N}"
            )));
        }
        let voxels = shape
            .iter()
            .try_fold(1_usize, |count, &len| count.checked_mul(len))
            .ok_or_else(|| KwaversError::InvalidInput(format!("grid {shape:?} overflows usize")))?;
        let mut strides = [0; N];
        if voxels > 0 {
            let mut stride = 1;
            for axis in (0..N).rev() {
                strides[axis] = stride;
                stride *= shape[axis].max(1);
            }
        }
        let mut graph = Self {
            shape,
            strides,
            spacing,
            directions: Vec::with_capacity(N),
            edges: vec![0; voxels],
        };
        for axis in 0..N {
            let mut offset = [0; N];
            offset[axis] = 1;
            graph.push_direction(offset);
        }
        graph.rebuild_edges();
        Ok(graph)
    }

    /// [`Self::new`] with unit spacing: differences in grid-index units.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn unit(shape: [usize; N]) -> KwaversResult<Self> {
        Self::new(shape, [1.0; N])
    }

    /// Add the face diagonals `e_a + e_b` and `e_a − e_b` (`a < b`) to the
    /// stencil, each scaled by `1/√(h_a² + h_b²)`: the four-direction TV
    /// stencil (Zhang et al. 2023, PMC10745410) in every coordinate plane.
    /// Frozen voxels stay frozen.
    ///
    /// # Errors
    /// Returns `Err` if the stencil would exceed 15 directions (`N > 3`).
    pub fn with_face_diagonals(mut self) -> KwaversResult<Self> {
        let total = self.directions.len() + N * N.saturating_sub(1);
        if total > MAX_DIRECTIONS {
            return Err(KwaversError::InvalidInput(format!(
                "grid graph holds at most {MAX_DIRECTIONS} directions, the face diagonals \
                 of rank {N} need {total}"
            )));
        }
        for a in 0..N {
            for b in a + 1..N {
                for sign in [1, -1] {
                    let mut offset = [0; N];
                    offset[a] = 1;
                    offset[b] = sign;
                    self.push_direction(offset);
                }
            }
        }
        self.rebuild_edges();
        Ok(self)
    }

    /// The same graph (stencil, edges and frozen voxels) with every scale
    /// rebuilt for `spacing`: `s_d = 1/|δ_d ⊙ h|`. `with_spacing([1.0; N])`
    /// measures the differences in grid cells, the units of a per-cell
    /// weight ([`super::RegularizationWeight::PerCell`]).
    ///
    /// # Errors
    /// Returns `Err` if a spacing is not finite and positive.
    pub fn with_spacing(mut self, spacing: [f64; N]) -> KwaversResult<Self> {
        validate_spacing(spacing)?;
        self.spacing = spacing;
        for direction in &mut self.directions {
            direction.scale = 1.0 / offset_length(direction.offset, spacing);
        }
        Ok(self)
    }

    /// Hold the voxels where `frozen` (row-major) is `true` fixed: every edge
    /// that touches one is removed. Masks accumulate over repeated calls.
    ///
    /// # Errors
    /// Returns `Err` if `frozen` does not have one entry per voxel.
    pub fn with_frozen(mut self, frozen: &[bool]) -> KwaversResult<Self> {
        if frozen.len() != self.edges.len() {
            return Err(KwaversError::InvalidInput(format!(
                "frozen mask has {} entries for {} voxels",
                frozen.len(),
                self.edges.len()
            )));
        }
        for (bits, _) in self.edges.iter_mut().zip(frozen).filter(|(_, &f)| f) {
            *bits = FROZEN_BIT;
        }
        self.rebuild_edges();
        Ok(self)
    }

    /// [`Self::with_frozen`] from a mask array of the grid's shape, in any
    /// memory layout.
    ///
    /// # Errors
    /// Returns `Err` if `frozen` does not have the grid's shape.
    pub fn with_frozen_view(self, frozen: ArrayView<'_, bool, N>) -> KwaversResult<Self> {
        if frozen.shape() != self.shape {
            return Err(KwaversError::InvalidInput(format!(
                "frozen mask shape {:?} differs from grid {:?}",
                frozen.shape(),
                self.shape
            )));
        }
        with_row_major(frozen, |mask| self.with_frozen(mask))
    }

    /// Grid shape.
    #[must_use]
    pub const fn shape(&self) -> [usize; N] {
        self.shape
    }

    /// Grid spacing the stencil scales were built from.
    #[must_use]
    pub const fn spacing(&self) -> [f64; N] {
        self.spacing
    }

    /// Number of voxels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    /// Whether the grid has no voxels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Whether the stencil is the axis stencil (no diagonals).
    #[must_use]
    pub fn is_axis_stencil(&self) -> bool {
        self.directions.len() == N
    }

    /// Whether `voxel` (row-major) is frozen.
    #[must_use]
    pub fn is_frozen(&self, voxel: usize) -> bool {
        self.edges[voxel] & FROZEN_BIT != 0
    }

    /// Upper bound `4·Σ_d s_d²` on the spectral radius of `L = DᵀD`, over the
    /// directions that have an edge in the full grid (Gershgorin: each voxel
    /// has at most a forward and a backward edge per direction). For the
    /// unit axis stencil this is `4d`, `d` the axes longer than one cell
    /// (Strang 1999, *SIAM Rev.* 41(1), 135: DCT-II eigenvalues
    /// `2 − 2cos(πk/n)` per axis); 0 when no direction has an edge.
    #[must_use]
    pub fn laplacian_bound(&self) -> f64 {
        self.directions
            .iter()
            .filter(|d| (0..N).all(|a| d.offset[a].unsigned_abs() < self.shape[a]))
            .map(|d| 4.0 * d.scale * d.scale)
            .sum()
    }

    pub(super) fn directions(&self) -> &[Direction<N>] {
        &self.directions
    }

    pub(super) fn edge_bits(&self) -> &[u32] {
        &self.edges
    }

    /// The neighbour across direction `d` of `voxel`, forward or backward,
    /// if that edge exists.
    pub(super) fn neighbour(&self, voxel: usize, d: usize, forward: bool) -> Option<usize> {
        let bit = if forward {
            d as u32
        } else {
            BACKWARD_SHIFT + d as u32
        };
        (self.edges[voxel] & (1 << bit) != 0).then(|| {
            voxel.wrapping_add_signed(if forward { 1 } else { -1 } * self.directions[d].flat)
        })
    }

    fn push_direction(&mut self, offset: [isize; N]) {
        let flat = (0..N)
            .map(|a| offset[a] * self.strides[a] as isize)
            .sum::<isize>();
        self.directions.push(Direction {
            offset,
            flat,
            scale: 1.0 / offset_length(offset, self.spacing),
        });
    }

    /// Recompute every edge bit from the stencil and the frozen flags: an
    /// edge exists when its far end is inside the grid and neither end is
    /// frozen.
    fn rebuild_edges(&mut self) {
        let mut index = [0_usize; N];
        for voxel in 0..self.edges.len() {
            if self.edges[voxel] & FROZEN_BIT == 0 {
                let mut bits = 0_u32;
                for (d, direction) in self.directions.iter().enumerate() {
                    let edge = |sign: isize| {
                        (0..N).all(|a| {
                            let next = index[a] as isize + sign * direction.offset[a];
                            (0..self.shape[a] as isize).contains(&next)
                        }) && self.edges[voxel.wrapping_add_signed(sign * direction.flat)]
                            & FROZEN_BIT
                            == 0
                    };
                    bits |= u32::from(edge(1)) << d;
                    bits |= u32::from(edge(-1)) << (BACKWARD_SHIFT + d as u32);
                }
                self.edges[voxel] = bits;
            }
            for axis in (0..N).rev() {
                index[axis] += 1;
                if index[axis] < self.shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }
    }
}

/// Reject a spacing that is not finite and positive on every axis.
fn validate_spacing<const N: usize>(spacing: [f64; N]) -> KwaversResult<()> {
    match spacing.iter().find(|h| !h.is_finite() || **h <= 0.0) {
        Some(h) => Err(KwaversError::InvalidInput(format!(
            "grid graph spacing must be finite and positive, got {h} in {spacing:?}"
        ))),
        None => Ok(()),
    }
}

/// Physical length `|δ ⊙ h|` of a stencil offset.
fn offset_length<const N: usize>(offset: [isize; N], spacing: [f64; N]) -> f64 {
    (0..N)
        .map(|a| (offset[a] as f64 * spacing[a]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Run `f` on the row-major values of `view`: its own slice when it is
/// dense row-major, otherwise a copy (the cold path of a strided view).
pub(super) fn with_row_major<T: Copy, R, const N: usize>(
    view: ArrayView<'_, T, N>,
    f: impl FnOnce(&[T]) -> R,
) -> R {
    match view.as_slice() {
        Some(slice) => f(slice),
        None => f(&view.iter().copied().collect::<Vec<_>>()),
    }
}

/// Run `f` on the row-major values of `view` and keep its writes: the
/// view's own slice when dense row-major, otherwise a copy written back.
pub(super) fn with_row_major_mut<T: Copy, R, const N: usize>(
    mut view: ArrayViewMut<'_, T, N>,
    f: impl FnOnce(&mut [T]) -> R,
) -> R {
    if let Some(slice) = view.as_mut_slice() {
        return f(slice);
    }
    let (indices, mut values): (Vec<[usize; N]>, Vec<T>) = view
        .as_view()
        .indexed_iter()
        .map(|(index, &value)| (index, value))
        .unzip();
    let result = f(&mut values);
    for (index, value) in indices.into_iter().zip(values) {
        if let Ok(dst) = view.get_mut(index) {
            *dst = value;
        }
    }
    result
}
