//! Burgers equation analytical Fubini-Blackstock solution.
//!
//! The lossless 1D Burgers equation in retarded-time form is
//!
//! ```text
//! dP/dz = (beta / (rho0 c0^3)) P dP/dtau
//! ```
//!
//! For a monochromatic source, the harmonic amplitudes are the Fubini series
//! before the shock and Blackstock's (1966) exact continuation after it; both
//! come from the single [`fubini_harmonic_amplitude`] in `analytical::wave`.

mod solution;

#[cfg(test)]
mod tests;

/// Re-export of the one plane-wave harmonic-amplitude function (#1843).
pub use crate::analytical::wave::fubini_harmonic_amplitude;
/// Canonical Bessel Jₙ (workspace SSOT) re-exported for the harmonic-amplitude
/// tests.
#[cfg(test)]
pub(crate) use kwavers_math::jn as bessel_j;
pub use solution::burgers_equation;
