//! First-order smoothness (Sobolev H¹ seminorm) penalty on a [`GridGraph`],
//! one implementation for every rank `N` and real field.
//!
//! # Functional
//!
//! With the graph's differences `(D_d m)_c = s_d·(m_{c+δ_d} − m_c)` (no
//! difference across the boundary, the discrete Neumann condition of
//! Chambolle 2004, eq. 2.1, and none touching a frozen voxel):
//!
//! ```text
//! S(m) = ½ Σ_c Σ_d (D_d m)²_c,        ∇S(m) = DᵀD m = L m
//! ```
//!
//! On the axis stencil with physical spacing (`s_α = 1/h_α`) this is
//! `½ Σ_c Σ_α ((m_{c+e_α} − m_c)/h_α)²`, the midpoint-rule discretisation of
//! `½∫|∇m|² dV` divided by the cell volume, in units of `m²/metre²`: a weight
//! `w` then has units of objective per (`m`/metre)², and the penalty of a
//! given continuous field does not depend on the dx : dz ratio. `L` is the
//! weighted graph Laplacian; its spectral radius is below
//! [`GridGraph::laplacian_bound`] (`4d` for the unit axis stencil), so a
//! gradient step of size `τ` on `w·S` alone is stable for `τ·w·bound ≤ 2`.

use super::config::RegularizationConfig;
use super::grid_graph::{with_row_major, with_row_major_mut, GridGraph, FORWARD_MASK};
use eunomia::RealField;
use leto::{ArrayView, ArrayViewMut};

impl<const N: usize> GridGraph<N> {
    /// Visit every forward edge `(c, c + δ_d)` with the coefficient
    /// `weight·s_d²`, in row-major voxel order and stencil order.
    fn for_each_weighted_edge<T: RealField>(
        &self,
        weight: T,
        mut visit: impl FnMut(usize, usize, T),
    ) {
        let coefficients: Vec<(isize, T)> = self
            .directions()
            .iter()
            .map(|d| (d.flat, weight * T::from_f64(d.scale * d.scale)))
            .collect();
        for (voxel, &bits) in self.edge_bits().iter().enumerate() {
            let mut forward = bits & FORWARD_MASK;
            while forward != 0 {
                let d = forward.trailing_zeros() as usize;
                forward &= forward - 1;
                let (flat, coefficient) = coefficients[d];
                visit(voxel, voxel.wrapping_add_signed(flat), coefficient);
            }
        }
    }

    /// Add `weight·L·model`, the gradient of `(weight/2)·Σ_c Σ_d (D_d m)²_c`,
    /// to `gradient` (row-major values on this grid; see the module docs).
    ///
    /// # Panics
    /// Panics if `gradient` or `model` does not have one value per voxel.
    pub fn add_smoothness_gradient<T: RealField>(
        &self,
        gradient: &mut [T],
        model: &[T],
        weight: T,
    ) {
        assert_eq!(
            gradient.len(),
            self.len(),
            "smoothness gradient length differs from grid"
        );
        assert_eq!(
            model.len(),
            self.len(),
            "smoothness model length differs from grid"
        );
        self.for_each_weighted_edge(weight, |voxel, next, coefficient| {
            let flux = coefficient * (model[next] - model[voxel]);
            gradient[voxel] -= flux;
            gradient[next] += flux;
        });
    }

    /// The smoothness penalty `(weight/2)·Σ_c Σ_d (D_d m)²_c` of `model`
    /// (row-major values on this grid); its gradient is
    /// [`Self::add_smoothness_gradient`].
    ///
    /// # Panics
    /// Panics if `model` does not have one value per voxel.
    #[must_use]
    pub fn smoothness_energy<T: RealField>(&self, model: &[T], weight: T) -> T {
        assert_eq!(
            model.len(),
            self.len(),
            "smoothness model length differs from grid"
        );
        let mut sum = T::ZERO;
        self.for_each_weighted_edge(T::ONE, |voxel, next, coefficient| {
            let d = model[next] - model[voxel];
            sum = (coefficient * d).scalar_fmadd(d, sum);
        });
        T::from_f64(0.5) * weight * sum
    }
}

/// Add `weight·L·model`, the gradient of the first-order smoothness penalty
/// `(weight/2)·Σ_c Σ_d (D_d m)²_c` on `graph` (spacing, stencil and frozen
/// voxels come from the graph; see the module docs), to `gradient`. Adding
/// it to an objective gradient makes a descent step smooth the model; frozen
/// voxels get no term and free voxels are smoothed only toward free
/// neighbours (the masked graph Laplacian, Chung 1997, *Spectral Graph
/// Theory*, §1.2).
///
/// Dense row-major views are used in place; any other layout is copied.
///
/// # Panics
///
/// Panics if `gradient` or `model` does not have the graph's shape.
pub fn add_smoothness_gradient<T: RealField, const N: usize>(
    graph: &GridGraph<N>,
    gradient: ArrayViewMut<'_, T, N>,
    model: ArrayView<'_, T, N>,
    weight: T,
) {
    assert_eq!(
        gradient.shape(),
        graph.shape(),
        "smoothness gradient shape differs from grid"
    );
    assert_eq!(
        model.shape(),
        graph.shape(),
        "smoothness model shape differs from grid"
    );
    with_row_major(model, |model| {
        with_row_major_mut(gradient, |gradient| {
            graph.add_smoothness_gradient(gradient, model, weight);
        });
    });
}

/// The smoothness penalty `(weight/2)·Σ_c Σ_d (D_d m)²_c` on `graph`; its
/// gradient is [`add_smoothness_gradient`].
///
/// # Panics
///
/// Panics if `model` does not have the graph's shape.
#[must_use]
pub fn smoothness_energy<T: RealField, const N: usize>(
    graph: &GridGraph<N>,
    model: ArrayView<'_, T, N>,
    weight: T,
) -> T {
    assert_eq!(
        model.shape(),
        graph.shape(),
        "smoothness model shape differs from grid"
    );
    with_row_major(model, |model| graph.smoothness_energy(model, weight))
}

impl RegularizationConfig {
    /// Upper bound `w·`[`GridGraph::laplacian_bound`] on the spectral radius
    /// of the smoothness Hessian `w·L` on `graph` (see the module docs);
    /// 0 when the weight is not positive.
    #[must_use]
    pub fn smoothness_lipschitz<const N: usize>(&self, graph: &GridGraph<N>) -> f64 {
        graph.laplacian_bound() * self.smoothness_weight.max(0.0)
    }
}
