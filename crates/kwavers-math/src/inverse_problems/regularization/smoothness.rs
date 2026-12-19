//! First-order smoothness (Sobolev H¹ seminorm) penalty, shared by the 1-D,
//! 2-D and 3-D regularizers through one implementation generic over `N`.
//!
//! # Functional
//!
//! With the unit-spaced forward differences `(D⁺_α m)_c = m_{c+e_α} − m_c`
//! (and no difference on the last plane along axis α, the discrete Neumann
//! boundary of Chambolle 2004, eq. 2.1):
//!
//! ```text
//! S(m) = ½ Σ_c |D⁺m|²_c,        ∇S(m) = D⁺ᵀD⁺ m = L m
//! ```
//!
//! `L` is the graph Laplacian of the grid (the negative of the discrete
//! Neumann Laplacian `Δ`); its eigenvalues lie in `[0, 4d)` with `d` the
//! number of axes longer than one cell (Strang 1999, SIAM Rev. 41(1):135,
//! DCT-II eigenvalues `2 − 2cos(πk/n)` per axis), so a gradient step of
//! size `τ` on `w·S` alone is stable for `τ·w·4d ≤ 2`.

use super::config::RegularizationConfig;
use leto::{ArrayView, ArrayViewMut};

/// Add `weight · L·model`, the gradient of the first-order smoothness
/// (Sobolev H¹ seminorm) penalty `(weight/2)·Σ_c |D⁺m|²_c`, to `gradient`.
///
/// `D⁺` takes unit-spaced forward differences along each axis and none across
/// the last plane of an axis (the discrete Neumann boundary of Chambolle 2004,
/// *J. Math. Imaging Vis.* 20, eq. 2.1), so `L = D⁺ᵀD⁺` is the grid's graph
/// Laplacian (`−Δ_N`) and adding `weight·L·m` to an objective gradient makes a
/// descent step smooth the model. Axes of length one contribute no
/// differences, so quasi-lower-dimensional grids keep the prior on their
/// active axes. The spectral radius of `L` is below `4d` for `d` axes longer
/// than one cell (Strang 1999, *SIAM Rev.* 41(1), 135, DCT-II eigenvalues
/// `2 − 2cos(πk/n)` per axis), so a gradient step of size `τ` on this term
/// alone is stable for `τ·weight·4d ≤ 2`.
///
/// One implementation for every rank `N`: the 1-D/2-D/3-D model regularizers
/// and time-domain FWI share it.
///
/// # Panics
///
/// Panics if `gradient` and `model` have different shapes.
pub fn add_smoothness_gradient<const N: usize>(
    gradient: ArrayViewMut<'_, f64, N>,
    model: ArrayView<'_, f64, N>,
    weight: f64,
) {
    add_graph_laplacian(gradient, model, weight, None);
}

/// [`add_smoothness_gradient`] on the graph of free voxels: every difference
/// that touches a voxel where `frozen` is `true` is dropped, so free voxels
/// are smoothed only toward free neighbours and frozen voxels get no term.
/// This is the gradient of `(weight/2)·Σ_{(c, c+e_α) both free} (m_{c+e_α} − m_c)²`
/// ([`smoothness_energy`]), the masked graph Laplacian `L_free·m` (Chung 1997,
/// *Spectral Graph Theory*, §1.2); it keeps a known, fixed region such as a
/// skull from pulling the reconstructed voxels beside it toward its values.
///
/// # Panics
///
/// Panics if `gradient`, `model` and `frozen` do not all have one shape.
pub fn add_masked_smoothness_gradient<const N: usize>(
    gradient: ArrayViewMut<'_, f64, N>,
    model: ArrayView<'_, f64, N>,
    weight: f64,
    frozen: ArrayView<'_, bool, N>,
) {
    add_graph_laplacian(gradient, model, weight, Some(&frozen));
}

/// The smoothness penalty `(weight/2)·Σ_c |D⁺m|²_c` itself (Neumann edges,
/// unit spacing), over the differences between free voxels when `frozen` is
/// given; its gradient is [`add_smoothness_gradient`] or
/// [`add_masked_smoothness_gradient`].
///
/// # Panics
///
/// Panics if `frozen` and `model` have different shapes.
#[must_use]
pub fn smoothness_energy<const N: usize>(
    model: ArrayView<'_, f64, N>,
    weight: f64,
    frozen: Option<ArrayView<'_, bool, N>>,
) -> f64 {
    let mut sum = 0.0;
    for_each_edge(&model, frozen.as_ref(), |index, next| {
        let d = model[next] - model[index];
        sum = d.mul_add(d, sum);
    });
    0.5 * weight * sum
}

/// Visit every forward difference `(c, c + e_α)` of the grid whose two ends
/// are free.
fn for_each_edge<const N: usize>(
    model: &ArrayView<'_, f64, N>,
    frozen: Option<&ArrayView<'_, bool, N>>,
    mut visit: impl FnMut([usize; N], [usize; N]),
) {
    let shape = model.shape();
    if let Some(mask) = frozen {
        assert_eq!(mask.shape(), shape, "frozen mask and model shapes differ");
    }
    let free = |index: [usize; N]| frozen.is_none_or(|mask| !mask[index]);
    for (index, _) in model.indexed_iter() {
        if !free(index) {
            continue;
        }
        for axis in 0..N {
            if index[axis] + 1 < shape[axis] {
                let mut next = index;
                next[axis] += 1;
                if free(next) {
                    visit(index, next);
                }
            }
        }
    }
}

fn add_graph_laplacian<const N: usize>(
    mut gradient: ArrayViewMut<'_, f64, N>,
    model: ArrayView<'_, f64, N>,
    weight: f64,
    frozen: Option<&ArrayView<'_, bool, N>>,
) {
    assert_eq!(
        gradient.shape(),
        model.shape(),
        "smoothness gradient and model shapes differ"
    );
    for_each_edge(&model, frozen, |index, next| {
        let flux = weight * (model[next] - model[index]);
        gradient[index] -= flux;
        gradient[next] += flux;
    });
}

impl RegularizationConfig {
    /// Upper bound `4d·w` on the spectral radius of the smoothness Hessian
    /// `w·L` on a grid of `shape` (see the module docs), `d` being the number
    /// of axes longer than one cell; 0 when the weight is not positive.
    #[must_use]
    pub fn smoothness_lipschitz(&self, shape: &[usize]) -> f64 {
        let active = shape.iter().filter(|&&len| len > 1).count();
        4.0 * active as f64 * self.smoothness_weight.max(0.0)
    }
}
