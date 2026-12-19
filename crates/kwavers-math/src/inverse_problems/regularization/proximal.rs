//! Closed-form proximal operators of the separable penalties.
//!
//! `prox_{τ·g}(v) = argmin_u ½‖u − v‖² + τ·g(u)` (Parikh & Boyd 2014,
//! *Proximal Algorithms*, Found. Trends Optim. 1(3):127, eq. 1.1). A
//! forward-backward step `x⁺ = prox_{τ·g}(x − τ·∇f(x))` with these is
//! stable for any penalty weight, unlike an explicit step on `w·x` (needs
//! `τ·(L_f + w) < 2`) or on the non-smooth `w·sign(x)` (cycles at zero).

use super::config::RegularizationConfig;
use eunomia::RealField;

/// Soft-thresholding, the proximal operator of `threshold·|u|`
/// (Parikh & Boyd 2014, §6.5.2): `sign(v)·max(|v| − threshold, 0)`.
///
/// Generic over the real field so `f32` image pipelines (neural
/// beamforming) and `f64` solvers share one implementation (kwavers#1869).
/// A NaN `value` maps to zero, like any value inside the threshold band.
#[must_use]
pub fn soft_threshold<T: RealField>(value: T, threshold: T) -> T {
    if value > threshold {
        value - threshold
    } else if value < -threshold {
        value + threshold
    } else {
        T::ZERO
    }
}

impl RegularizationConfig {
    /// Proximal operator of the separable part, `step·(t/2·u² + l·|u|)`
    /// with `t = tikhonov_weight` and `l = l1_weight` (the elastic net;
    /// Parikh & Boyd 2014, §6.5.3): `soft(v, step·l)/(1 + step·t)`.
    ///
    /// Adding `t/2·‖u‖²` to any penalty `φ` composes exactly:
    /// `prox_{step·(φ + t/2·‖·‖²)}(v) = prox_{s·φ}(v/(1 + step·t))` with
    /// `s = step/(1 + step·t)` (Parikh & Boyd 2014, §2.2); [`Self::tikhonov_scale`]
    /// returns that `1/(1 + step·t)`.
    #[must_use]
    pub fn separable_proximal(&self, value: f64, step: f64) -> f64 {
        let l1 = self.l1_weight.max(0.0);
        soft_threshold(value, step * l1) * self.tikhonov_scale(step)
    }

    /// `1/(1 + step·t)` for `t = tikhonov_weight` (0 when not positive).
    #[must_use]
    pub fn tikhonov_scale(&self, step: f64) -> f64 {
        1.0 / step.mul_add(self.tikhonov_weight.max(0.0), 1.0)
    }
}
