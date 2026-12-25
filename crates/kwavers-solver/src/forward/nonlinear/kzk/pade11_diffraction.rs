//! # Padé `[1,1]` diffraction operator
//!
//! Rational approximation of the exact Helmholtz propagator valid for
//! beam half-angles up to ~35°, compared with ~17° for the paraxial KZK.
//!
//! ## Transfer function
//!
//! ```text
//! H_pade11(k_T) = exp(i φ₁₁),   φ₁₁ = k₀ Δz · (−s/2) / (1 − s/4)
//! ```
//!
//! where s = (k_T/k₀)². For s → 0 this reduces to exp(−i k_T² Δz/(2k₀)),
//! the standard KZK paraxial propagator. For evanescent modes (s > 1)
//! the same amplitude-decay treatment as `WideAngleDiffractionOperator`
//! is applied: exp(−√(k_T²−k₀²)·Δz).
//!
//! ## Validity
//!
//! The `[1,1]` Padé error is O(s³): accurate through ~35° beam half-angle.
//! The WideAngle exact scheme should be used above ~35° or when exact
//! angular spectrum accuracy is required.
//!
//! ## References
//!
//! - Collins MD (1993). "A higher-order parabolic equation for wave propagation
//!   in an ocean overlying a fluid-solid bottom." J. Acoust. Soc. Am. 93(4),
//!   1671–1682. DOI:10.1121/1.406832
//! - Feit MD, Fleck JA (1978). "Light propagation in graded-index optical
//!   fibers." Appl. Opt. 17(24), 3990–3998. DOI:10.1364/AO.17.003990
//! - Lee Y-S, Hamilton MF (1995). J. Acoust. Soc. Am. 97(2), 906–917.

use kwavers_math::fft::Complex64;

use super::transverse_diffraction::{evanescent, TransverseDiffraction, TransverseScheme};

/// Padé `[1,1]` propagator, valid up to about 35°.
#[derive(Debug)]
pub struct Pade11;

impl TransverseScheme for Pade11 {
    fn transfer(kt2: f64, k0: f64, step_size: f64) -> Complex64 {
        let k02 = k0 * k0;
        if kt2 >= k02 {
            return evanescent(kt2, k0, step_size);
        }
        let s = kt2 / k02;
        let denom = 1.0 - s / 4.0;
        Complex64::from_polar(1.0, k0 * step_size * (-s / 2.0) / denom)
    }
}

/// Padé `[1,1]` diffraction of the complex KZK field.
pub type Pade11DiffractionOperator = TransverseDiffraction<Pade11>;
