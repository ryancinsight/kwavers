//! Safety Monitoring and Limit Checking
//!
//! This module provides real-time safety monitoring for clinical therapy sessions.
//! The thermal index is a heating estimate, not the index defined in IEC 62359.
//!
//! ## Safety Metrics
//!
//! - **Thermal Index (TI)**: Indicates potential for tissue heating
//! - **Mechanical Index (MI)**: Indicates potential for mechanical bioeffects
//! - **Cavitation Dose**: Time-integrated cavitation activity
//! - **Temperature Rise**: Spatial temperature increase from baseline
//!
//! ## Clinical Guidelines
//!
//! - TI < 6.0: Generally safe for most applications
//! - MI < 1.9: Generally safe for diagnostic applications
//! - MI < 0.7: Recommended for fetal imaging
//!
//! ## References
//!
//! - IEC 62359:2010: "Ultrasonics - Field characterization"
//! - FDA 510(k) Guidance: "Ultrasound Devices"
//! - Apfel & Holland (1991): "Gaseous cavitation thresholds"

use kwavers_core::constants::numerical::{MHZ_TO_HZ, MPA_TO_PA};
use kwavers_core::error::KwaversResult;

use super::super::config::{AcousticTherapyParams, TherapyIntegrationSafetyLimits};
use super::super::state::{AcousticField, SafetyMetrics, TherapyIntegrationSafetyStatus};

#[cfg(test)]
mod tests;

/// Update safety metrics based on current acoustic field
///
/// Estimates the thermal index and computes the mechanical index and cavitation
/// dose. Call it after each therapy step.
///
/// # Arguments
///
/// - `safety_metrics`: Current safety metrics (will be updated)
/// - `acoustic_field`: Current acoustic field
/// - `acoustic_params`: Therapy acoustic parameters
/// - `dt`: Time step (s)
/// - `cavitation_activity`: Optional cavitation activity field
///
/// # Safety Metrics Calculated
///
/// - **Thermal Index (TI)**: Estimated soft-tissue temperature rise in °C, not the
///   index defined in IEC 62359:
///   TI = α · I_spta · d² / k, with I_spta = duty cycle · p_peak² / (2 · ρ₀ · c₀),
///   where α is 0.5 dB/(cm·MHz) in Np/m, d is 1 cm and k is the thermal
///   conductivity of water
///
/// - **Mechanical Index (MI)**: Based on FDA guidance
///   MI = PNP / sqrt(f)
///   where PNP is the peak negative pressure in MPa and f the frequency in MHz
///
/// - **Cavitation Dose**: Time-integrated cavitation activity
///   Based on Apfel & Holland (1991) cavitation threshold models
///
/// # Clinical Guidelines
///
/// - TI < 6.0: Generally safe for most applications
/// - MI < 1.9: Generally safe for diagnostic applications
/// - MI < 0.7: Recommended for fetal imaging
/// - Cavitation dose should be monitored for histotripsy applications
///
/// # References
///
/// - IEC 62359:2010: "Ultrasonics - Field characterization"
/// - FDA 510(k) Guidance: "Ultrasound Devices"
/// - Apfel & Holland (1991): "Gaseous cavitation thresholds"
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn update_safety_metrics(
    safety_metrics: &mut SafetyMetrics,
    acoustic_field: &AcousticField,
    acoustic_params: &AcousticTherapyParams,
    dt: f64,
    cavitation_activity: Option<&leto::Array3<f64>>,
) -> KwaversResult<()> {
    // Estimate soft-tissue Thermal Index (dimensionless ΔT / 1 °C proxy)
    // from absorbed Spatial-Peak Temporal-Average intensity:
    //   I_spta = duty_cycle · p_peak² / (2 · ρ₀ · c₀)
    //   ΔT     = α · I_spta · d² / k,   with d = 1 cm and α = 0.5 dB/(cm·MHz).
    // Using spatial-peak |p| makes the estimate invariant to zero-padding the
    // simulation domain and scales linearly with frequency and duty cycle.
    let p_peak = acoustic_field
        .pressure
        .iter()
        .fold(0.0_f64, |acc, &p| acc.max(p.abs()));
    let rho0 = kwavers_core::constants::fundamental::DENSITY_WATER_NOMINAL;
    let c0 = kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
    let k_thermal = kwavers_core::constants::thermodynamic::THERMAL_CONDUCTIVITY_WATER;
    let alpha_np_m =
        0.5 * 100.0 * std::f64::consts::LN_10 / 20.0 * (acoustic_params.frequency / MHZ_TO_HZ);
    let duty = acoustic_params.duty_cycle.clamp(0.0, 1.0);
    let i_spta = duty * (p_peak * p_peak) / (2.0 * rho0 * c0);
    let depth_m = 0.01;
    safety_metrics.thermal_index = alpha_np_m * i_spta * depth_m * depth_m / k_thermal;

    // Mechanical Index (FDA 510(k) guidance, IEC 62359):
    // MI = p_neg_peak_derated [MPa] / sqrt(f_center [MHz])
    //    = (pnp_Pa / MPA_TO_PA) / sqrt(f_Hz / MHZ_TO_HZ)
    safety_metrics.mechanical_index =
        (acoustic_params.pnp / MPA_TO_PA) / (acoustic_params.frequency / MHZ_TO_HZ).sqrt();

    // Update cavitation dose (time-integrated cavitation activity)
    if let Some(cavitation) = cavitation_activity {
        let current_dose = cavitation.iter().sum::<f64>() * dt;
        safety_metrics.cavitation_dose += current_dose;
    }

    Ok(())
}

/// Check if therapy is within safety limits
///
/// Evaluates current safety metrics against configured limits.
/// Returns the first safety violation encountered, or Safe if all limits are satisfied.
///
/// # Arguments
///
/// - `safety_metrics`: Current safety metrics
/// - `safety_limits`: Configured safety limits
/// - `current_time`: Current therapy session time (s)
///
/// # Returns
///
/// Safety status indicating whether therapy is safe or which limit was exceeded
///
/// # Safety Logic
///
/// Checks are performed in order of severity:
/// 1. Time limit (session duration)
/// 2. Thermal index (tissue heating)
/// 3. Mechanical index (mechanical bioeffects)
/// 4. Cavitation dose (cumulative cavitation)
///
/// # Clinical Response
///
/// When a safety limit is exceeded:
/// - **ThermalLimitExceeded**: Pause therapy, allow tissue cooling
/// - **MechanicalLimitExceeded**: Reduce acoustic power immediately
/// - **CavitationLimitExceeded**: Stop therapy, assess tissue damage
/// - **TimeLimitExceeded**: Terminate therapy session
pub fn check_safety_limits(
    safety_metrics: &SafetyMetrics,
    safety_limits: &TherapyIntegrationSafetyLimits,
    current_time: f64,
) -> TherapyIntegrationSafetyStatus {
    // Check time limit first (most straightforward constraint)
    if current_time > safety_limits.max_treatment_time {
        return TherapyIntegrationSafetyStatus::TimeLimitExceeded;
    }

    // Check thermal index (tissue heating concern)
    if safety_metrics.thermal_index > safety_limits.thermal_index_max {
        return TherapyIntegrationSafetyStatus::ThermalLimitExceeded;
    }

    // Check mechanical index (mechanical bioeffects concern)
    if safety_metrics.mechanical_index > safety_limits.mechanical_index_max {
        return TherapyIntegrationSafetyStatus::MechanicalLimitExceeded;
    }

    // Check cavitation dose (cumulative damage concern)
    if safety_metrics.cavitation_dose > safety_limits.cavitation_dose_max {
        return TherapyIntegrationSafetyStatus::CavitationLimitExceeded;
    }

    // All checks passed
    TherapyIntegrationSafetyStatus::Safe
}
