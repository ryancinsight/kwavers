//! Smoothed isotropic total variation (TV), shared by the 2-D and 3-D
//! regularizers through one implementation generic over the dimension `N`.
//!
//! # Functional
//!
//! On a unit-spaced grid with forward differences
//! `(D⁺_α m)_c = m_{c+e_α} − m_c` (and `D⁺_α m = 0` on the last plane along
//! axis α, the discrete Neumann boundary of Chambolle 2004, eq. 2.1):
//!
//! ```text
//! E(m) = Σ_c √(|D⁺m|²_c + ε),        ε = RegularizationConfig::tv_epsilon
//! ```
//!
//! This is the smoothed Rudin–Osher–Fatemi functional (Rudin, Osher & Fatemi
//! 1992, eq. 2.1; smoothing as in Vogel 2002, *Computational Methods for
//! Inverse Problems*, eq. 8.4, with `β = ε`).
//!
//! # Gradient
//!
//! With the flux `p_α(c) = (D⁺_α m)_c / N_c`, `N_c = √(|D⁺m|²_c + ε)`,
//!
//! ```text
//! ∂E/∂m_c = Σ_α [ p_α(c − e_α) − p_α(c) ] = −(div⁻ p)_c
//! ```
//!
//! i.e. the discrete `−div(∇m / √(|∇m|² + ε))` with the backward-difference
//! divergence that is the negative adjoint of `D⁺` (Chambolle 2004, eq. 2.2).
//! Each cell's forward flux is scattered to both cells of its difference, so
//! both the self term and the backward-neighbour terms are included exactly.

use leto::{ArrayView, ArrayViewMut};

/// Forward differences of `model` at `index` (zero on the last plane along
/// each axis) and the smoothed norm `√(|D⁺m|² + ε)`.
fn forward_differences<const N: usize>(
    model: &ArrayView<'_, f64, N>,
    index: [usize; N],
    value: f64,
    epsilon: f64,
) -> ([f64; N], f64) {
    let shape = model.shape();
    let mut diffs = [0.0; N];
    let mut squared = epsilon;
    for axis in 0..N {
        if index[axis] + 1 < shape[axis] {
            let mut next = index;
            next[axis] += 1;
            let d = model[next] - value;
            diffs[axis] = d;
            squared = d.mul_add(d, squared);
        }
    }
    (diffs, squared.sqrt())
}

/// Smoothed isotropic TV `E(m) = Σ_c √(|D⁺m|²_c + ε)` over every axis
/// (Rudin, Osher & Fatemi 1992, eq. 2.1, smoothed as in Vogel 2002, eq. 8.4;
/// see the module docs). Axes of length one contribute no differences, so a
/// 2-D model is the `nz = 1` case of a 3-D one.
#[must_use]
pub fn tv_energy<const N: usize>(model: ArrayView<'_, f64, N>, epsilon: f64) -> f64 {
    model
        .indexed_iter()
        .map(|(index, &value)| forward_differences(&model, index, value, epsilon).1)
        .sum()
}

/// Add `weight · ∂E/∂m` of [`tv_energy`] to `gradient`: the backward-difference
/// divergence `−div(∇m/√(|∇m|² + ε))`, the negative adjoint of `D⁺`
/// (Chambolle 2004, eq. 2.2; see the module docs). One implementation for
/// every rank `N`: the 2-D/3-D model regularizers and the elastic FWI share it.
///
/// # Panics
///
/// Panics if `gradient` and `model` have different shapes.
pub fn add_tv_gradient<const N: usize>(
    mut gradient: ArrayViewMut<'_, f64, N>,
    model: ArrayView<'_, f64, N>,
    weight: f64,
    epsilon: f64,
) {
    assert_eq!(
        gradient.shape(),
        model.shape(),
        "TV gradient and model shapes differ"
    );
    for (index, &value) in model.indexed_iter() {
        let (diffs, norm) = forward_differences(&model, index, value, epsilon);
        for (axis, &d) in diffs.iter().enumerate() {
            if index[axis] + 1 < model.shape()[axis] {
                let flux = weight * d / norm;
                let mut next = index;
                next[axis] += 1;
                gradient[index] -= flux;
                gradient[next] += flux;
            }
        }
    }
}
