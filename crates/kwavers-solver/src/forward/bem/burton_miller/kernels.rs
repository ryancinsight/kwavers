use kwavers_math::fft::Complex64;

use super::assembler::BurtonMillerAssembler;
use crate::forward::bem::geometry::{dot, norm_sq, scale, sub};
use crate::forward::bem::green::green_helmholtz;

impl BurtonMillerAssembler {
    /// ∂²G/(∂n_x ∂n_y) — hypersingular kernel (Colton & Kress 2013, §3.3, Theorem 3.3).
    ///
    /// With R = |y − x|, r̂ = (y − x)/R and G from [`green_helmholtz`]:
    /// `G·[(k² − 3/R² + 3ik/R)(r̂·n_x)(r̂·n_y) + (1/R² − ik/R)(n_x·n_y)]`.
    /// Returns zero for R < 1e-10.
    pub(super) fn double_normal_derivative(
        k: f64,
        collocation: &[f64; 3],
        point: &[f64; 3],
        normal_y: &[f64; 3],
        normal_x: &[f64; 3],
    ) -> Complex64 {
        let d = sub(*point, *collocation);
        let r = norm_sq(d).sqrt();
        if r < 1e-10 {
            return Complex64::new(0.0, 0.0);
        }
        let rhat = scale(d, 1.0 / r);
        let cos_nx = dot(rhat, *normal_x);
        let cos_ny = dot(rhat, *normal_y);
        let nxny = dot(*normal_x, *normal_y);
        let (g, _) = green_helmholtz(k, *collocation, *point);
        let coeff_cos = Complex64::new(k.mul_add(k, -(3.0 / (r * r))), 3.0 * k / r);
        let coeff_nx = Complex64::new(1.0 / (r * r), -k / r);
        g * (coeff_cos * (cos_nx * cos_ny) + coeff_nx * nxny)
    }
}
