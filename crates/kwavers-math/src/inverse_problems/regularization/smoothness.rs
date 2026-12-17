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
    mut gradient: ArrayViewMut<'_, f64, N>,
    model: ArrayView<'_, f64, N>,
    weight: f64,
) {
    let shape = model.shape();
    assert_eq!(
        gradient.shape(),
        shape,
        "smoothness gradient and model shapes differ"
    );
    for (index, &value) in model.indexed_iter() {
        for axis in 0..N {
            if index[axis] + 1 < shape[axis] {
                let mut next = index;
                next[axis] += 1;
                let flux = weight * (model[next] - value);
                gradient[index] -= flux;
                gradient[next] += flux;
            }
        }
    }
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
