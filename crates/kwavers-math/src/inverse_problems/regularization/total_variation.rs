//! Smoothed isotropic total variation (TV) on a [`GridGraph`], one
//! implementation for every rank `N`, stencil and real field.
//!
//! # Functional
//!
//! With the graph's differences `(D_d m)_c = s_d·(m_{c+δ_d} − m_c)` (none
//! across the boundary, the discrete Neumann condition of Chambolle 2004,
//! eq. 2.1, and none touching a frozen voxel):
//!
//! ```text
//! E(m) = Σ_c √(Σ_d (D_d m)²_c + ε),        ε = RegularizationConfig::tv_epsilon
//! ```
//!
//! This is the smoothed Rudin–Osher–Fatemi functional (Rudin, Osher & Fatemi
//! 1992, eq. 2.1; smoothing as in Vogel 2002, *Computational Methods for
//! Inverse Problems*, eq. 8.4, with `β = ε`). With physical spacing
//! (`s_α = 1/h_α`) `D m` is the gradient in `m` per metre, so `E` is the
//! cell-sum of `|∇m|` and a weight has units of objective per (`m`/metre);
//! `ε` has units of (`m`/metre)². With the face diagonals in the stencil it
//! is the four-direction TV (Zhang et al. 2023, PMC10745410).
//!
//! # Gradient
//!
//! With the flux `p_d(c) = (D_d m)_c / N_c`, `N_c = √(Σ_d (D_d m)²_c + ε)`,
//!
//! ```text
//! ∂E/∂m_c = Σ_d s_d·[ p_d(c − δ_d) − p_d(c) ] = (Dᵀp)_c
//! ```
//!
//! the backward-difference divergence that is the negative adjoint of `D`
//! (Chambolle 2004, eq. 2.2). Each cell's forward flux is scattered to both
//! cells of its difference, so the self and backward-neighbour terms are
//! both included exactly.

use super::grid_graph::{
    with_row_major, with_row_major_mut, GridGraph, FORWARD_MASK, MAX_DIRECTIONS,
};
use eunomia::RealField;
use leto::{ArrayView, ArrayViewMut};

impl<const N: usize> GridGraph<N> {
    /// Visit every voxel with its forward differences `(next, s_d, s_d·Δ)` and
    /// smoothed norm `√(Σ_d (D_d m)² + ε)`.
    fn for_each_tv_cell<T: RealField>(
        &self,
        model: &[T],
        epsilon: T,
        mut visit: impl FnMut(usize, &[(usize, T, T)], T),
    ) {
        let scales: Vec<(isize, T)> = self
            .directions()
            .iter()
            .map(|d| (d.flat, T::from_f64(d.scale)))
            .collect();
        let mut diffs = [(0, T::ZERO, T::ZERO); MAX_DIRECTIONS];
        for (voxel, &bits) in self.edge_bits().iter().enumerate() {
            let mut forward = bits & FORWARD_MASK;
            let mut count = 0;
            let mut squared = epsilon;
            while forward != 0 {
                let d = forward.trailing_zeros() as usize;
                forward &= forward - 1;
                let (flat, scale) = scales[d];
                let next = voxel.wrapping_add_signed(flat);
                let difference = scale * (model[next] - model[voxel]);
                squared = difference.scalar_fmadd(difference, squared);
                diffs[count] = (next, scale, difference);
                count += 1;
            }
            visit(voxel, &diffs[..count], squared.sqrt());
        }
    }

    /// Smoothed TV `E(m) = Σ_c √(Σ_d (D_d m)²_c + ε)` of `model` (row-major
    /// values on this grid; see the module docs). A voxel without forward
    /// edges contributes `√ε`.
    ///
    /// # Panics
    /// Panics if `model` does not have one value per voxel.
    #[must_use]
    pub fn tv_energy<T: RealField>(&self, model: &[T], epsilon: T) -> T {
        assert_eq!(model.len(), self.len(), "TV model length differs from grid");
        let mut sum = T::ZERO;
        self.for_each_tv_cell(model, epsilon, |_, _, norm| sum += norm);
        sum
    }

    /// Add `weight·∂E/∂m` of [`Self::tv_energy`] to `gradient`: the
    /// backward-difference divergence `Dᵀ(Dm/√(|Dm|² + ε))` (Chambolle 2004,
    /// eq. 2.2; see the module docs).
    ///
    /// # Panics
    /// Panics if `gradient` or `model` does not have one value per voxel.
    pub fn add_tv_gradient<T: RealField>(
        &self,
        gradient: &mut [T],
        model: &[T],
        weight: T,
        epsilon: T,
    ) {
        assert_eq!(
            gradient.len(),
            self.len(),
            "TV gradient length differs from grid"
        );
        assert_eq!(model.len(), self.len(), "TV model length differs from grid");
        self.for_each_tv_cell(model, epsilon, |voxel, diffs, norm| {
            for &(next, scale, difference) in diffs {
                let flux = weight * scale * difference / norm;
                gradient[voxel] -= flux;
                gradient[next] += flux;
            }
        });
    }
}

/// Smoothed isotropic TV `E(m) = Σ_c √(Σ_d (D_d m)²_c + ε)` on `graph`
/// (Rudin, Osher & Fatemi 1992, eq. 2.1, smoothed as in Vogel 2002, eq. 8.4;
/// see the module docs). Axes of length one contribute no differences, so a
/// 2-D model is the `nz = 1` case of a 3-D one.
///
/// # Panics
///
/// Panics if `model` does not have the graph's shape.
#[must_use]
pub fn tv_energy<T: RealField, const N: usize>(
    graph: &GridGraph<N>,
    model: ArrayView<'_, T, N>,
    epsilon: T,
) -> T {
    assert_eq!(
        model.shape(),
        graph.shape(),
        "TV model shape differs from grid"
    );
    with_row_major(model, |model| graph.tv_energy(model, epsilon))
}

/// Add `weight · ∂E/∂m` of [`tv_energy`] on `graph` to `gradient`: the
/// backward-difference divergence `Dᵀ(Dm/√(|Dm|² + ε))` (Chambolle 2004,
/// eq. 2.2). Spacing, stencil and frozen voxels come from the graph, so a
/// masked inversion's TV term does not couple across the mask (kwavers#1926).
/// Dense row-major views are used in place; any other layout is copied.
///
/// # Panics
///
/// Panics if `gradient` or `model` does not have the graph's shape.
pub fn add_tv_gradient<T: RealField, const N: usize>(
    graph: &GridGraph<N>,
    gradient: ArrayViewMut<'_, T, N>,
    model: ArrayView<'_, T, N>,
    weight: T,
    epsilon: T,
) {
    assert_eq!(
        gradient.shape(),
        graph.shape(),
        "TV gradient shape differs from grid"
    );
    assert_eq!(
        model.shape(),
        graph.shape(),
        "TV model shape differs from grid"
    );
    with_row_major(model, |model| {
        with_row_major_mut(gradient, |gradient| {
            graph.add_tv_gradient(gradient, model, weight, epsilon);
        });
    });
}
