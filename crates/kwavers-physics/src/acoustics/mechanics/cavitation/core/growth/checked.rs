//! Domain-checked rectified diffusion entry point.

use super::{rectified_diffusion_rate, RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO};
use kwavers_core::error::{KwaversError, KwaversResult, PhysicsError};

/// Checked form of [`rectified_diffusion_rate`]: same molar gas flux rate
/// [mol/s], but rejects inputs outside the law's domain of validity instead
/// of silently returning an extrapolation artifact.
///
/// # Errors
/// - Returns [`KwaversError::Physics`] when `ambient_pressure` is not
///   positive (the pressure ratio is undefined) or when
///   `acoustic_pressure / ambient_pressure` is not at most
///   [`RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO`] (small-amplitude regime
///   violated; the bubble is in inertial collapse and the flux has no
///   meaning). Both tests carry explicit NaN disjuncts so they also
///   reject NaN, whose comparisons are all false — the convention of
///   the Bader checked variant.
pub fn rectified_diffusion_rate_checked(
    radius: f64,            // [m]
    ambient_pressure: f64,  // [Pa]
    acoustic_pressure: f64, // [Pa]
    frequency: f64,         // [Hz]
    diffusivity: f64,       // [m²/s]
    concentration: f64,     // [mol/m³]
) -> KwaversResult<f64> {
    if ambient_pressure <= 0.0 || ambient_pressure.is_nan() {
        return Err(KwaversError::Physics(PhysicsError::InvalidParameter {
            parameter: "ambient_pressure".to_owned(),
            value: ambient_pressure,
            reason: "Ambient pressure must be positive for the pressure ratio to be defined"
                .to_owned(),
        }));
    }
    let pressure_ratio = acoustic_pressure / ambient_pressure;
    if pressure_ratio > RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO || pressure_ratio.is_nan() {
        return Err(KwaversError::Physics(PhysicsError::InvalidParameter {
            parameter: "acoustic_pressure / ambient_pressure".to_owned(),
            value: pressure_ratio,
            reason: format!(
                "Eller-Flynn rectified-diffusion law is valid only for P_ac/P0 <= {RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO} (small-amplitude oscillation); got {pressure_ratio:.1}"
            ),
        }));
    }
    Ok(rectified_diffusion_rate(
        radius,
        ambient_pressure,
        acoustic_pressure,
        frequency,
        diffusivity,
        concentration,
    ))
}
