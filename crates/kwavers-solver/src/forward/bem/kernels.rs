//! The four Helmholtz boundary-integral kernels at one source/field pair.
//!
//! With x the collocation (observation) point, y the integration point,
//! R = |y − x|, r̂ = (y − x)/R and G = e^{ikR}/(4πR) from
//! [`green_helmholtz`] (time convention e^{−iωt}, so G is outgoing):
//!
//! ```text
//! S  = G                          single layer
//! K  = ∂G/∂n_y  = ∇_y G · n_y     double layer
//! K' = ∂G/∂n_x  = −∇_y G · n_x    adjoint double layer
//! T  = ∂²G/(∂n_x ∂n_y)            hypersingular
//!    = G·[(k² − 3/R² + 3ik/R)(r̂·n_x)(r̂·n_y) + (1/R² − ik/R)(n_x·n_y)]
//! ```
//!
//! (Colton & Kress 2013, *Inverse Acoustic and Electromagnetic Scattering
//! Theory*, 3rd ed., §3.1–3.3.) Every boundary-element assembly in this module
//! (`BemSolver`, `BurtonMillerAssembler`, field evaluation) evaluates its
//! kernels here, so the sign conventions live in one place.

use kwavers_math::fft::Complex64;

use super::geometry::{dot, norm_sq, scale, sub};
use super::green::green_helmholtz;

/// Index of the single-layer kernel S in a [`boundary_kernels`] array.
pub(crate) const SINGLE: usize = 0;
/// Index of the double-layer kernel K.
pub(crate) const DOUBLE: usize = 1;
/// Index of the adjoint double-layer kernel K'.
pub(crate) const ADJOINT: usize = 2;
/// Index of the hypersingular kernel T.
pub(crate) const HYPERSINGULAR: usize = 3;

/// `[S, K, K', T]` at collocation point `x` (normal `n_x`) and integration
/// point `y` (normal `n_y`). Returns zeros when y coincides with x (R below
/// [`green_helmholtz`]'s 1e-12 m cutoff); the caller regularises that case.
#[inline]
#[must_use]
pub(crate) fn boundary_kernels(
    k: f64,
    x: [f64; 3],
    n_x: [f64; 3],
    y: [f64; 3],
    n_y: [f64; 3],
) -> [Complex64; 4] {
    let [g, dg_dny, dg_dnx] = layer_kernels(k, x, n_x, y, n_y);
    [g, dg_dny, dg_dnx, hypersingular_kernel(k, x, y, n_y, n_x)]
}

/// `[S, K, K']` at `x` (normal `n_x`) and `y` (normal `n_y`): the weakly
/// and strongly singular kernels without the hypersingular one, which the
/// Galerkin assembly replaces by Maue's integration by parts and the
/// representation formula does not need.
#[inline]
#[must_use]
pub(crate) fn layer_kernels(
    k: f64,
    x: [f64; 3],
    n_x: [f64; 3],
    y: [f64; 3],
    n_y: [f64; 3],
) -> [Complex64; 3] {
    let (g, grad_y) = green_helmholtz(k, x, y);
    let dg_dny = grad_y[0] * n_y[0] + grad_y[1] * n_y[1] + grad_y[2] * n_y[2];
    let dg_dnx = -(grad_y[0] * n_x[0] + grad_y[1] * n_x[1] + grad_y[2] * n_x[2]);
    [g, dg_dny, dg_dnx]
}

/// K⁰ = ∂G₀/∂n_y with G₀ = 1/(4πR), the static (k = 0) double layer at
/// `x` and `y` (normal `n_y`): the kernel of the rigid-body free term
/// `c_i = −σ Σ_j K⁰_ij` of nodal collocation (see
/// `burton_miller/assembler.rs`). The k = 0 case of [`layer_kernels`], so
/// it shares its sign convention.
#[inline]
#[must_use]
pub(crate) fn static_double_layer(x: [f64; 3], y: [f64; 3], n_y: [f64; 3]) -> Complex64 {
    layer_kernels(0.0, x, n_y, y, n_y)[DOUBLE]
}

/// ∂²G/(∂n_x ∂n_y), the hypersingular kernel (Colton & Kress 2013, §3.3).
///
/// Returns zero for R < 1e-10, where the integral must be taken as a
/// Hadamard finite part (see `hypersingular.rs`).
#[inline]
#[must_use]
pub fn hypersingular_kernel(
    k: f64,
    x: [f64; 3],
    y: [f64; 3],
    n_y: [f64; 3],
    n_x: [f64; 3],
) -> Complex64 {
    let d = sub(y, x);
    let r = norm_sq(d).sqrt();
    if r < 1e-10 {
        return Complex64::ZERO;
    }
    let rhat = scale(d, 1.0 / r);
    let cos_nx = dot(rhat, n_x);
    let cos_ny = dot(rhat, n_y);
    let nxny = dot(n_x, n_y);
    let (g, _) = green_helmholtz(k, x, y);
    let coeff_cos = Complex64::new(k.mul_add(k, -(3.0 / (r * r))), 3.0 * k / r);
    let coeff_nn = Complex64::new(1.0 / (r * r), -k / r);
    g * (coeff_cos * (cos_nx * cos_ny) + coeff_nn * nxny)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::numerical::FOUR_PI;

    /// Parallel normals n_x = n_y = ẑ, y above x:
    /// ∂²G/(∂n_x ∂n_y) = G·[k² + 2ik/R − 2/R²].
    #[test]
    fn hypersingular_parallel_normals_matches_formula() {
        let (k, r) = (2.0, 1.0);
        let (x, y, n) = ([0.0; 3], [0.0, 0.0, r], [0.0, 0.0, 1.0]);
        let result = hypersingular_kernel(k, x, y, n, n);
        let (g, _) = green_helmholtz(k, x, y);
        let expected = g * Complex64::new(k * k - 2.0 / (r * r), 2.0 * k / r);
        assert!((result - expected).norm() < 1e-12);
    }

    /// Static limit k = 0: ∂²G/(∂n_x ∂n_y) = (n_x·n_y − 3 cos cos)/(4πR³).
    #[test]
    fn hypersingular_static_limit_matches_dipole_kernel() {
        let r = 2.0;
        let n = [0.0, 0.0, 1.0];
        let result = hypersingular_kernel(0.0, [0.0; 3], [r, 0.0, 0.0], n, n);
        let expected = 1.0 / (FOUR_PI * r * r * r);
        assert!((result - Complex64::new(expected, 0.0)).norm() < 1e-14);
    }

    /// All three of r̂, n_x, n_y mutually perpendicular gives zero; coincident
    /// points give zero (finite part handled elsewhere).
    #[test]
    fn hypersingular_zero_cases() {
        let t = hypersingular_kernel(
            5.0,
            [0.0; 3],
            [1.5, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        );
        assert!(t.norm() < 1e-14);
        let n = [0.0, 0.0, 1.0];
        assert_eq!(
            hypersingular_kernel(2.0, [0.0; 3], [1e-11, 0.0, 0.0], n, n),
            Complex64::ZERO
        );
    }

    /// K⁰ is the static dipole kernel −(y − x)·n_y/(4πR³) (Colton & Kress
    /// 2013, §3.1, with ∇_y(1/R) = −(y − x)/R³).
    #[test]
    fn static_double_layer_is_the_dipole_kernel() {
        let (x, y, n_y) = ([0.1, -0.2, 0.05], [0.7, 0.4, -0.3], [0.0, -0.28, 0.96]);
        let d = sub(y, x);
        let r = norm_sq(d).sqrt();
        let expected = -dot(d, n_y) / (FOUR_PI * r * r * r);
        let got = static_double_layer(x, y, n_y);
        assert!((got - Complex64::new(expected, 0.0)).norm() < 1e-15 * expected.abs());
    }

    /// K, K' and T agree with central differences of G in x and y
    /// (n_x, n_y oblique so every term of T is exercised).
    #[test]
    fn kernels_match_finite_differences() {
        let k = 3.0;
        let x = [0.1, -0.2, 0.05];
        let y = [0.7, 0.4, -0.3];
        let n_x = [0.6, 0.0, 0.8];
        let n_y = [0.0, -0.28, 0.96];
        let h = 1e-5;
        let shift =
            |p: [f64; 3], n: [f64; 3], s: f64| [p[0] + s * n[0], p[1] + s * n[1], p[2] + s * n[2]];
        let g = |a: [f64; 3], b: [f64; 3]| green_helmholtz(k, a, b).0;
        let [_, kk, kp, tt] = boundary_kernels(k, x, n_x, y, n_y);
        let fd_k = (g(x, shift(y, n_y, h)) - g(x, shift(y, n_y, -h))) / (2.0 * h);
        let fd_kp = (g(shift(x, n_x, h), y) - g(shift(x, n_x, -h), y)) / (2.0 * h);
        let dk = |xx: [f64; 3]| boundary_kernels(k, xx, n_x, y, n_y)[DOUBLE];
        let fd_t = (dk(shift(x, n_x, h)) - dk(shift(x, n_x, -h))) / (2.0 * h);
        assert!((kk - fd_k).norm() < 1e-6 * kk.norm());
        assert!((kp - fd_kp).norm() < 1e-6 * kp.norm());
        assert!((tt - fd_t).norm() < 1e-5 * tt.norm());
    }
}
