//! Wide-angle KZK diffraction operator using the exact Helmholtz propagator.
//!
//! # Wide-angle diffraction propagator
//!
//! In the retarded-time frame (τ = t − z/c₀) the KZK diffraction sub-step
//! is solved by the spectral transfer function:
//!
//! ```text
//! H_WA(k_T) = exp(i (kz − k₀) Δz)
//!
//! kz = √(k₀² − k_T²)   for k_T ≤ k₀  (propagating modes)
//! kz = 0; amplitude decay = exp(−√(k_T² − k₀²) Δz)   for k_T > k₀  (evanescent)
//! ```
//!
//! This is the exact solution of the Helmholtz equation reduced to the retarded
//! frame; the paraxial approximation kz−k₀ ≈ −k_T²/(2k₀) recovers the standard
//! KZK propagator.
//!
//! # Validity
//!
//! Valid for all propagating angles (0°–90°); not restricted to the paraxial
//! cone. Evanescent modes are correctly attenuated rather than oscillated.

use kwavers_math::fft::Complex64;

use super::transverse_diffraction::{evanescent, TransverseDiffraction, TransverseScheme};

/// Exact Helmholtz propagator, valid for every propagating angle.
#[derive(Debug)]
pub struct WideAngle;

impl TransverseScheme for WideAngle {
    fn transfer(kt2: f64, k0: f64, step_size: f64) -> Complex64 {
        let k02 = k0 * k0;
        if kt2 > k02 {
            return evanescent(kt2, k0, step_size);
        }
        let kz = (k02 - kt2).sqrt();
        Complex64::from_polar(1.0, (kz - k0) * step_size)
    }
}

/// Wide-angle diffraction of the complex KZK field.
pub type WideAngleDiffractionOperator = TransverseDiffraction<WideAngle>;
