//! # Padé `[2,2]` diffraction operator
//!
//! Second-order rational approximation matching the exact Helmholtz propagator
//! through O(s³), valid for beam half-angles up to ~55°.
//!
//! ## Transfer function
//!
//! ```text
//! H_pade22(k_T) = exp(i φ₂₂)
//! φ₂₂ = k₀ Δz · (−s/2 + s²/4) / (1 − 3s/4 + s²/16)
//! ```
//!
//! The denominator 1 − 3s/4 + s²/16 ≥ 5/16 for all propagating modes (s ≤ 1),
//! ensuring numerical stability. Evanescent modes use amplitude decay.
//!
//! ## Validity
//!
//! The `[2,2]` Padé error is O(s⁴): accurate through ~55° beam half-angle.
//!
//! ## References
//!
//! - Collins MD (1993). J. Acoust. Soc. Am. 93(4), 1671–1682.

use kwavers_math::fft::Complex64;

use super::transverse_diffraction::{evanescent, TransverseDiffraction, TransverseScheme};

/// Padé `[2,2]` propagator, valid up to about 55°.
#[derive(Debug)]
pub struct Pade22;

impl TransverseScheme for Pade22 {
    fn transfer(kt2: f64, k0: f64, step_size: f64) -> Complex64 {
        let k02 = k0 * k0;
        if kt2 >= k02 {
            return evanescent(kt2, k0, step_size);
        }
        let s = kt2 / k02;
        let numerator = -s / 2.0 + s * s / 4.0;
        let denominator = 1.0 - 3.0 * s / 4.0 + s * s / 16.0;
        Complex64::from_polar(1.0, k0 * step_size * numerator / denominator)
    }
}

/// Padé `[2,2]` diffraction of the complex KZK field.
pub type Pade22DiffractionOperator = TransverseDiffraction<Pade22>;
