//! Cross-IC comparison at a single operating point: run a list of `(name, R_on, Q_g)` candidate
//! pulser ICs through the loss model and report each one's device heat, efficiency, thermal duty
//! headroom and matching-tank parameters so the design can pick a part.

use super::rating::max_safe_duty;
use super::reactive::{driver_efficiency, load_quality_factor, tuning_inductor_h};
use super::DEFAULT_THETA_JC_K_PER_W;
use super::{pulser_dissipation, DriverIc, LossStudy};
use crate::{Frequency, TemperatureDifference};

/// Cross-component comparison at a single operating point.
#[derive(Debug, Clone)]
pub struct ComponentComparison {
    /// Component part number.
    pub part_number: String,
    /// Total device heat (W): device-side dynamic loss + gate-drive loss + reverse-recovery loss.
    /// This is the full thermal load the IC package must dissipate; it drives the thermal headroom
    /// calculation and the `efficiency` comparison across ICs.
    pub total_w: f64,
    /// Device-side dynamic switching loss (W): the device's R_on fraction of `D·f·C·V²`.
    /// Lower R_on reduces this term; the complement (`dynamic_series_r`) goes into the external
    /// damping resistor and is not affected by which IC is fitted.
    pub device_w: f64,
    /// Power conversion efficiency (0–1).
    pub efficiency: f64,
    /// Maximum safe duty cycle (0–1) at the operating point.
    pub max_duty: f64,
    /// Series tuning inductance that resonates the load capacitance (µH).
    pub tuning_uh: f64,
    /// Loaded Q factor of the resonant tank.
    pub load_q: f64,
}

/// Compare multiple driver ICs at one operating point.
/// The operating conditions are shared across named ICs.
#[must_use]
pub fn compare_driver_ics_at(
    frequency: Frequency,
    study: LossStudy,
    ics: &[DriverIc<'_>],
) -> Vec<ComponentComparison> {
    ics.iter()
        .map(|&ic| {
            let op = study.operating_point(frequency, ic);
            let freq_hz = op.drive_hz.into_base();
            let d = pulser_dissipation(&op);
            // Efficiency for IC comparison uses device-only losses; the external series
            // damping resistor dissipates the same energy regardless of which IC is fitted
            // (it is not part of the IC under evaluation).
            let eta = driver_efficiency(study.acoustic.into_base(), d.device_total);
            let md = max_safe_duty(
                study.duty,
                TemperatureDifference::from_base(d.device_total * DEFAULT_THETA_JC_K_PER_W),
                study.allowed_rise,
            );
            let l_uh = tuning_inductor_h(op.c_load_f.into_base(), freq_hz) * 1e6;
            let q = load_quality_factor(
                op.c_load_f.into_base(),
                freq_hz,
                op.r_series_ohm.into_base(),
            );
            ComponentComparison {
                part_number: ic.name.to_string(),
                total_w: d.device_total,
                device_w: d.dynamic_device,
                efficiency: eta,
                max_duty: md,
                tuning_uh: l_uh,
                load_q: q,
            }
        })
        .collect()
}
