//! Finite-difference Helmholtz residual for time-harmonic acoustic fields.
//!
//! In a homogeneous medium with sound speed `c0`, a time-harmonic
//! pressure phasor `p(x, y, z)` (or an instantaneous harmonic snapshot)
//! at angular frequency `ω = 2π·f0` satisfies the homogeneous Helmholtz
//! equation in source-free regions:
//!
//!   ∇²p + k²p = 0,   k = ω / c0.
//!
//! **Important (#1397):** A real peak-rarefaction *envelope* field
//! (`|p(x)|`, such as `FocalKernel::field`) does **not** satisfy the
//! homogeneous Helmholtz equation — for a slowly varying envelope `A`
//! with `|∇²A| ≪ k²|A|`, the residual `R = ∇²A + k²A ≈ k²A` yields
//! `normalised_ratio ≈ 1` even for an exact wave field. Use
//! [`helmholtz_residual_complex_field`] on a complex pressure phasor
//! when checking Helmholtz consistency.
//!
//! This module computes the finite-difference Helmholtz residual
//! `R(x, y, z) = ∇²p + k²p` so it can be:
//!
//! 1. used as a soft physics-residual loss term during training of
//!    the parameterised field-surrogate PINN
//!    (`solver::inverse::pinn::ml::field_surrogate`), and
//! 2. measured on complex/instantaneous harmonic fields as a
//!    Helmholtz-consistency check.
//!
//! ## Numerical method
//!
//! Second-order central differences:
//!
//!   ∂²p/∂x² ≈ (p(x+dx) − 2·p(x) + p(x−dx)) / dx².
//!
//! Boundary voxels (one-cell shell) are filled with `0.0` since the
//! one-sided stencil is biased and uninformative for residual
//! analysis; callers should mask them out before computing
//! summary statistics.

use leto::Array3;

use super::kernel::FocalKernel;
use kwavers_core::constants::numerical::TWO_PI;

/// Default sound speed for water at body temperature (m/s). The
/// kernel cube is generated on a homogeneous water-equivalent medium,
/// so `c0 = 1500` is the canonical reference; callers can override
/// for tissue or layered media.
pub const HELMHOLTZ_C0_WATER: f64 = kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

/// Compute the real Helmholtz residual `R = ∇²p + k²p` at every voxel.
///
/// `p` should be a real instantaneous harmonic pressure field (e.g.
/// `cos(k·x)`). A peak-rarefaction envelope `|p(x)|` such as
/// `FocalKernel::field` does **not** satisfy `∇²p + k²p = 0` (#1397);
/// use [`helmholtz_residual_complex_field`] for complex phasors. `dx_m`
/// is the isotropic grid spacing. `f0` is the source centre frequency
/// in Hz; `c0` is the medium sound speed in m/s.
///
/// The output array has the same shape as `p`. Boundary voxels (the
/// one-cell shell on every face) are zero.
#[must_use]
pub fn helmholtz_residual_field(p: &Array3<f64>, dx_m: f64, f0: f64, c0: f64) -> Array3<f64> {
    debug_assert!(dx_m > 0.0);
    debug_assert!(f0 > 0.0);
    debug_assert!(c0 > 0.0);
    let [nx, ny, nz] = p.shape();
    let mut r = Array3::<f64>::zeros([nx, ny, nz]);
    if nx < 3 || ny < 3 || nz < 3 {
        return r;
    }
    let inv_dx2 = 1.0 / (dx_m * dx_m);
    let k = TWO_PI * f0 / c0;
    let k2 = k * k;
    for i in 1..(nx - 1) {
        for j in 1..(ny - 1) {
            for kk in 1..(nz - 1) {
                let pc = p[[i, j, kk]];
                let lap = (p[[i + 1, j, kk]] - 2.0 * pc + p[[i - 1, j, kk]] + p[[i, j + 1, kk]]
                    - 2.0 * pc
                    + p[[i, j - 1, kk]]
                    + p[[i, j, kk + 1]]
                    - 2.0 * pc
                    + p[[i, j, kk - 1]])
                    * inv_dx2;
                r[[i, j, kk]] = lap + k2 * pc;
            }
        }
    }
    r
}

/// Compute summary statistics for a complex Helmholtz residual field `R = ∇²p + k²p`
/// evaluated on a true time-harmonic pressure **phasor** (unlike the real peak-rarefaction
/// envelope stored in [`FocalKernel::field`], which does not satisfy the homogeneous
/// Helmholtz equation in general).
#[must_use]
pub fn helmholtz_residual_complex_field(
    p: &Array3<kwavers_math::fft::Complex64>,
    dx_m: f64,
    f0: f64,
    c0: f64,
) -> Array3<kwavers_math::fft::Complex64> {
    use kwavers_math::fft::Complex64;
    debug_assert!(dx_m > 0.0);
    debug_assert!(f0 > 0.0);
    debug_assert!(c0 > 0.0);
    let [nx, ny, nz] = p.shape();
    let mut r = Array3::from_elem([nx, ny, nz], Complex64::new(0.0, 0.0));
    if nx < 3 || ny < 3 || nz < 3 {
        return r;
    }
    let inv_dx2 = 1.0 / (dx_m * dx_m);
    let k = TWO_PI * f0 / c0;
    let k2 = k * k;
    for i in 1..(nx - 1) {
        for j in 1..(ny - 1) {
            for kk in 1..(nz - 1) {
                let pc = p[[i, j, kk]];
                let lap = (p[[i + 1, j, kk]]
                    + p[[i - 1, j, kk]]
                    + p[[i, j + 1, kk]]
                    + p[[i, j - 1, kk]]
                    + p[[i, j, kk + 1]]
                    + p[[i, j, kk - 1]]
                    - pc * 6.0)
                    * inv_dx2;
                r[[i, j, kk]] = lap + pc * k2;
            }
        }
    }
    r
}

/// Convenience wrapper: residual on a [`FocalKernel`]'s real envelope field array.
///
/// Deprecated: a peak-rarefaction envelope `|p(x)|` does **not** satisfy
/// `∇²|p| + k²|p| = 0` — slowly varying envelopes yield `normalised_ratio ≈ 1`
/// even for exact wave fields (#1397). Use [`helmholtz_residual_complex_field`]
/// on a complex pressure phasor instead.
#[deprecated(
    note = "Applying ∇² + k² to a real peak-rarefaction envelope (FocalKernel::field) yields normalised_ratio ≈ 1 even for exact fields (#1397); use `helmholtz_residual_complex_field` on a complex pressure phasor instead."
)]
#[must_use]
pub fn helmholtz_residual_kernel(kernel: &FocalKernel, c0: f64) -> Array3<f64> {
    helmholtz_residual_field(&kernel.field, kernel.dx_m, kernel.f0, c0)
}

/// Summary statistics for a Helmholtz-residual analysis.
#[derive(Debug, Clone, Copy)]
pub struct HelmholtzResidualStats {
    /// Maximum absolute residual over the interior (Pa/m²).
    pub max_abs: f64,
    /// RMS residual over the interior (Pa/m²).
    pub rms: f64,
    /// Maximum absolute envelope value (Pa) — useful for normalisation.
    pub p_max_abs: f64,
    /// Dimensionless residual ratio `rms / (k² · p_max_abs)`. Values
    /// `≪ 1` indicate that a harmonic (phasor or instantaneous) field is
    /// Helmholtz-consistent; for a slowly varying envelope `|p|`, this
    /// ratio approaches `1.0` even for an exact wave field (#1397).
    pub normalised_ratio: f64,
}

/// Compute summary statistics over the interior (boundary shell
/// excluded) of a residual field.
#[must_use]
pub fn helmholtz_residual_stats(
    residual: &Array3<f64>,
    p: &Array3<f64>,
    f0: f64,
    c0: f64,
) -> HelmholtzResidualStats {
    let [nx, ny, nz] = residual.shape();
    let mut max_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for i in 1..nx.saturating_sub(1) {
        for j in 1..ny.saturating_sub(1) {
            for kk in 1..nz.saturating_sub(1) {
                let r = residual[[i, j, kk]];
                if r.abs() > max_abs {
                    max_abs = r.abs();
                }
                sum_sq += r * r;
                count += 1;
            }
        }
    }
    let rms = if count > 0 {
        (sum_sq / count as f64).sqrt()
    } else {
        0.0
    };
    let p_max_abs = p.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let k = TWO_PI * f0 / c0;
    let scale = k * k * p_max_abs;
    let normalised_ratio = if scale > 0.0 { rms / scale } else { 0.0 };
    HelmholtzResidualStats {
        max_abs,
        rms,
        p_max_abs,
        normalised_ratio,
    }
}
