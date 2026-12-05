//! Unit conversion helpers shared across Rust crates and PyO3 bindings.
//!
//! Reference pressure-amplitude loss conversion is shared here so both CT
//! calibration and the medium power-law model use the same canonical units.
//! Frequency-dependent and spectral forms remain with the power-law model.

use aequitas::systems::si::quantities::ReciprocalLength;
use crate::constants::acoustic_parameters::DB_TO_NP;
use crate::constants::numerical::{CM_TO_M, TWO_PI};
use crate::error::{KwaversError, KwaversResult};

/// Convert pressure-amplitude loss in dB/cm to reciprocal metres.
#[must_use]
#[inline]
pub fn reference_loss_from_decibels_per_centimetre(decibels: f64) -> ReciprocalLength {
    ReciprocalLength::from_base(decibels * DB_TO_NP * CM_TO_M.recip())
}

/// Convert reference pressure-amplitude loss to dB/cm for wire interoperability.
#[must_use]
#[inline]
pub fn reference_loss_to_decibels_per_centimetre(loss: ReciprocalLength) -> f64 {
    loss.into_base() * (CM_TO_M / DB_TO_NP)
}

/// Convert temporal frequency in hertz and sound speed in metres per second to
/// wavenumber in radians per metre.
///
/// # Errors
/// Returns `KwaversError::InvalidInput` when `frequency_hz` is negative,
/// non-finite, or when `sound_speed_m_s` is not finite and positive.
pub fn frequency_to_wavenumber(frequency_hz: f64, sound_speed_m_s: f64) -> KwaversResult<f64> {
    if !sound_speed_m_s.is_finite() || sound_speed_m_s <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "sound_speed_m_s must be finite and > 0, got {sound_speed_m_s}"
        )));
    }
    if !frequency_hz.is_finite() || frequency_hz < 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "frequency_hz must be finite and >= 0, got {frequency_hz}"
        )));
    }
    Ok(TWO_PI * frequency_hz / sound_speed_m_s)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "test assertions: a failed unwrap is the test failure"
    )]

    use super::*;

    #[test]
    fn frequency_to_wavenumber_matches_definition() {
        let got = frequency_to_wavenumber(1.0e6, 1500.0).unwrap();
        let expected = TWO_PI * 1.0e6 / 1500.0;
        assert_eq!(got, expected);
    }
}
