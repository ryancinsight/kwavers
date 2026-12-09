//! Ultrasound dosimetry and safety indices for book chapter ch15.
//!
//! Covers: Mechanical Index (MI), Thermal Index soft tissue (TIS), bone (TIB),
//! and cranial bone (TIC), a closed-loop thermal fixture, and FDA output
//! limits. Shared biological-response laws live in Asclepius.

use aequitas::systems::si::quantities::{
    Frequency, Intensity, Length, Power, ThermodynamicTemperature, Time,
};
use asclepius::{
    response::thermal::{Cem43, TemperatureSamples},
    EquivalentExposure,
};
use kwavers_core::constants::medical::{
    PowerFrequency, PowerPerLength, IEC_TIB_POWER_DIVISOR, IEC_TIB_POWER_LENGTH_DIVISOR,
    IEC_TIC_COEFFICIENT, IEC_TIS_DIVISOR,
};
use kwavers_core::constants::numerical::SECONDS_PER_MINUTE;
use kwavers_core::constants::thermodynamic::KELVIN_OFFSET_C;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_core::validation::{validate_nonnegative_finite, validate_positive_finite};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Mechanical Index (MI).
///
/// ```text
/// MI = |p_r| / (1e6 · √(f_MHz))   [dimensionless]
/// ```
/// where `p_r` is the peak rarefactional pressure in Pa and
/// `f_MHz = f_hz / 1e6`.
///
/// FDA limit: MI ≤ 1.9 (general) or 0.23 (ophthalmic).
///
/// Delegates to the canonical
/// [`crate::acoustics::analysis::calculate_mechanical_index`] so the
/// book-chapter API and the production safety paths share a single contract.
///
/// # Reference
/// FDA, *Marketing Clearance of Diagnostic Ultrasound Systems and
/// Transducers*, Appendix A; IEC 62359 (2017) §7.2.
#[inline]
pub fn mechanical_index(p_neg_pa: f64, f_hz: f64) -> f64 {
    crate::acoustics::analysis::calculate_mechanical_index(p_neg_pa, f_hz)
}

/// Mechanical Index over a pressure field (array variant).
///
/// Applies [`mechanical_index`] element-wise to every sample in `p_field`:
/// ```text
/// MI_i = |p_field`i`| / (1e6 · √(f_MHz))
/// ```
///
/// # Arguments
/// * `p_field` – peak rarefactional pressures in `Pa`, any shape passed as 1-D
/// * `f_hz` – centre frequency in `Hz`
///
/// # Reference
/// FDA, *Marketing Clearance of Diagnostic Ultrasound Systems and
/// Transducers*, Appendix A; IEC 62359 (2017) §7.2.
#[must_use]
#[inline]
pub fn mechanical_index_field(p_field: &[f64], f_hz: f64) -> Vec<f64> {
    p_field.iter().map(|&p| mechanical_index(p, f_hz)).collect()
}

/// Mechanical Index for one pressure threshold over a frequency sweep.
///
/// Applies [`mechanical_index`] element-wise to `f_hz` while holding the peak
/// rarefactional pressure fixed. This is the canonical safety-curve form used
/// by BBB/LIFU parameter-space plots where an inertial-cavitation pressure
/// threshold is visualized across frequency.
#[must_use]
#[inline]
pub fn mechanical_index_frequency_sweep(p_neg_pa: f64, f_hz: &[f64]) -> Vec<f64> {
    f_hz.iter()
        .map(|&f| mechanical_index(p_neg_pa, f))
        .collect()
}

/// Cavitation-risk probability as a logistic function of Mechanical Index.
///
/// ```text
/// P_risk(MI) = 1 / (1 + exp[-s · (MI − MI_thr)])
/// ```
///
/// `MI_thr` is the MI value at 50% risk and `s` controls the transition
/// steepness. The model is a phenomenological safety-envelope map used by the
/// neuromodulation book examples to turn MI into a smooth risk contour; it is
/// not a substitute for a validated cavitation-threshold experiment.
///
/// Non-finite MI values are mapped to zero risk. Non-finite thresholds or
/// non-positive/non-finite slopes make the model invalid, so the returned field
/// is all zeros.
///
/// # Arguments
/// * `mechanical_index` – Mechanical Index samples [-]
/// * `threshold_mi` – MI at 50% cavitation risk [-]
/// * `slope` – logistic slope in reciprocal MI units; must be positive
#[must_use]
pub fn mechanical_index_cavitation_risk(
    mechanical_index: &[f64],
    threshold_mi: f64,
    slope: f64,
) -> Vec<f64> {
    if !(threshold_mi.is_finite() && slope.is_finite() && slope > 0.0) {
        return vec![0.0; mechanical_index.len()];
    }
    mechanical_index
        .iter()
        .map(|&mi| {
            if mi.is_finite() {
                1.0 / (1.0 + (-(slope * (mi - threshold_mi))).exp())
            } else {
                0.0
            }
        })
        .collect()
}

/// At-surface soft-tissue thermal index for one transmit pattern.
///
/// Also equals below-surface TIS in scanning mode (IEC 62359:2010+A1:2017
/// Eqs. (12), (22), and (23)). Supply bounded-square acoustic output power
/// from the 1 cm × 1 cm region at the transducer surface and the acoustic
/// working frequency. These diagnostic-ultrasound model components are
/// not a therapeutic exposure limit or a regulatory compliance assessment.
///
/// # Errors
/// Rejects invalid inputs or an index outside the finite physical domain.
///
/// ```compile_fail
/// use kwavers_physics::analytical::safety::thermal_index_soft_tissue;
/// use aequitas::systems::si::quantities::{Frequency, Length};
/// let _ = thermal_index_soft_tissue(Length::from_base(1.0), Frequency::from_base(1e6));
/// ```
#[inline]
pub fn thermal_index_soft_tissue(
    bounded_square_power: Power,
    working_frequency: Frequency,
) -> KwaversResult<f64> {
    validate_nonnegative_finite(
        "bounded_square_power",
        bounded_square_power.into_base(),
        "bounded-square output power must be finite and nonnegative",
    )?;
    validate_positive_finite(
        "working_frequency",
        working_frequency.into_base(),
        "acoustic working frequency must be finite and positive",
    )?;
    let numerator: PowerFrequency = bounded_square_power * working_frequency;
    let index = if numerator.into_base().is_finite() {
        (numerator / IEC_TIS_DIVISOR).into_base()
    } else {
        // A finite quotient can survive overflow of the unscaled product.
        (bounded_square_power * (working_frequency / IEC_TIS_DIVISOR)).into_base()
    };
    validate_nonnegative_finite("index", index, "thermal index must be finite")?;
    Ok(index)
}

/// Below-surface bone thermal index for one scanning transmit pattern.
///
/// IEC 62359:2010+A1:2017 Eq. (25) uses the at-surface TIS formula.
///
/// # Errors
/// Rejects invalid inputs or an index outside the finite physical domain.
#[inline]
pub fn thermal_index_bone_scanning(
    bounded_square_power: Power,
    working_frequency: Frequency,
) -> KwaversResult<f64> {
    thermal_index_soft_tissue(bounded_square_power, working_frequency)
}

/// Derated beam data at one depth for a non-scanning transmit pattern.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneThermalDepthSample {
    /// Beam-axis depth from the transducer surface.
    pub depth: Length,
    /// Acoustic output power, derated by 0.3 dB/(cm·MHz).
    pub derated_power: Power,
    /// Spatial-peak temporal-average intensity, derated by 0.3 dB/(cm·MHz).
    pub derated_ispta: Intensity,
}

/// Below-surface TIB and the beam-axis depth used to calculate it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneThermalIndexAtDepth {
    /// Dimensionless below-surface bone thermal index.
    pub index: f64,
    /// Selected beam-axis depth.
    pub depth: Length,
}

/// Below-surface bone thermal index for one non-scanning transmit pattern.
///
/// IEC 62359:2010+A1:2017 Eqs. (18)–(21) select the sample maximizing the
/// product of derated acoustic output power and derated spatial-peak
/// temporal-average intensity at or beyond 1.5 equivalent aperture diameters.
/// At that depth, take the smaller of the square-root and power-only branches.
/// Depth comparisons use coherent SI; ties in computed strength choose the
/// shallower sample. This is a diagnostic model component, not a compliance test.
///
/// # Errors
/// Returns an error for invalid inputs or if no sample reaches the break-point.
pub fn thermal_index_bone_non_scanning(
    samples: &[BoneThermalDepthSample],
    equivalent_aperture_diameter: Length,
) -> KwaversResult<BoneThermalIndexAtDepth> {
    validate_positive_finite(
        "equivalent_aperture_diameter",
        equivalent_aperture_diameter.into_base(),
        "equivalent aperture diameter must be finite and positive",
    )?;
    let break_point = equivalent_aperture_diameter * 1.5;
    validate_positive_finite(
        "break_point",
        break_point.into_base(),
        "break-point must be finite and positive",
    )?;
    let mut best: Option<(BoneThermalDepthSample, PowerPerLength)> = None;
    for &sample in samples {
        for (parameter, value) in [
            ("depth", sample.depth.into_base()),
            ("derated_power", sample.derated_power.into_base()),
            ("derated_ispta", sample.derated_ispta.into_base()),
        ] {
            validate_nonnegative_finite(parameter, value, "sample must be finite and nonnegative")?;
        }
        if sample.depth < break_point {
            continue;
        }

        // sqrt(P * I) has dimension W/m. Split the roots to avoid premature
        // overflow/underflow in the dimensional product.
        let strength = PowerPerLength::from_base(
            sample.derated_power.into_base().sqrt() * sample.derated_ispta.into_base().sqrt(),
        );
        validate_nonnegative_finite("strength", strength.into_base(), "strength must be finite")?;
        if best.is_none_or(|(previous, previous_strength)| {
            strength > previous_strength
                || (strength == previous_strength && sample.depth < previous.depth)
        }) {
            best = Some((sample, strength));
        }
    }
    let (sample, strength) = best.ok_or_else(|| {
        KwaversError::InvalidInput(
            "TIB requires a depth sample at or beyond the break-point".into(),
        )
    })?;
    let index = (strength / IEC_TIB_POWER_LENGTH_DIVISOR)
        .into_base()
        .min((sample.derated_power / IEC_TIB_POWER_DIVISOR).into_base());
    validate_nonnegative_finite("index", index, "thermal index must be finite")?;
    Ok(BoneThermalIndexAtDepth {
        index,
        depth: sample.depth,
    })
}

/// Displayed bone thermal index from per-pattern contributions.
///
/// IEC 62359:2010+A1:2017 §5.6.2, Table 1 adds the scanning indices to the
/// larger of the two non-scanning sums. Supply one below-surface scanning TIB
/// per scanning pattern, and one `(at_surface_tis, below_surface_tib)` pair per
/// non-scanning pattern. Compute each pattern's contribution with its own
/// working frequency and derated field as applicable. Either mode may be absent.
///
/// # Errors
/// Returns an error for negative or nonfinite contributions or a nonfinite sum.
pub fn thermal_index_bone_combined(
    scanning_tib: &[f64],
    non_scanning_tis_tib: &[(f64, f64)],
) -> KwaversResult<f64> {
    let mut scanning_sum = 0.0;
    let mut surface_sum = 0.0_f64;
    let mut below_surface_sum = 0.0_f64;
    for &tib in scanning_tib {
        validate_nonnegative_finite("scanning_tib", tib, "index must be finite and nonnegative")?;
        scanning_sum += tib;
    }
    for &(tis, tib) in non_scanning_tis_tib {
        validate_nonnegative_finite(
            "non_scanning_tis",
            tis,
            "index must be finite and nonnegative",
        )?;
        validate_nonnegative_finite(
            "non_scanning_tib",
            tib,
            "index must be finite and nonnegative",
        )?;
        surface_sum += tis;
        below_surface_sum += tib;
    }
    let index = scanning_sum + surface_sum.max(below_surface_sum);
    validate_nonnegative_finite("index", index, "combined thermal index must be finite")?;
    Ok(index)
}

/// Thermal Index for cranial bone (TIC).
///
/// IEC 62359:2010+A1:2017 Eqs. (17) and (24) divide total acoustic output
/// power by the equivalent aperture diameter and by 40 mW/cm. Compute the
/// diameter as `sqrt(4A/π)` using the output beam area for non-scanning modes
/// or scanned aperture area for scanning modes. This diagnostic model is not
/// a substitute for therapeutic dosimetry or regulatory compliance testing.
///
/// # Errors
/// Rejects invalid inputs or an index outside the finite physical domain.
#[inline]
pub fn thermal_index_cranial(
    output_power: Power,
    equivalent_aperture_diameter: Length,
) -> KwaversResult<f64> {
    validate_nonnegative_finite(
        "output_power",
        output_power.into_base(),
        "output power must be finite and nonnegative",
    )?;
    validate_positive_finite(
        "equivalent_aperture_diameter",
        equivalent_aperture_diameter.into_base(),
        "equivalent aperture diameter must be finite and positive",
    )?;
    let denominator: Power = IEC_TIC_COEFFICIENT * equivalent_aperture_diameter;
    let index = if denominator.into_base().is_finite() {
        (output_power / denominator).into_base()
    } else {
        ((output_power / equivalent_aperture_diameter) / IEC_TIC_COEFFICIENT).into_base()
    };
    validate_nonnegative_finite("index", index, "thermal index must be finite")?;
    Ok(index)
}

/// Rust-owned Chapter 7 focal-temperature and CEM43 dose fixture.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosedLoopCem43Fixture {
    /// Time axis in `s`.
    pub time_s: Vec<f64>,
    /// Fixed-power focal temperature trace [deg C].
    pub fixed_temperature_c: Vec<f64>,
    /// Feedback-controlled focal temperature trace [deg C].
    pub feedback_temperature_c: Vec<f64>,
    /// Under-driven focal temperature trace [deg C].
    pub underdrive_temperature_c: Vec<f64>,
    /// Cumulative CEM43 for the fixed-power trace in equivalent minutes.
    pub fixed_cem43_min: Vec<f64>,
    /// Cumulative CEM43 for the feedback trace in equivalent minutes.
    pub feedback_cem43_min: Vec<f64>,
    /// Cumulative CEM43 for the under-driven trace in equivalent minutes.
    pub underdrive_cem43_min: Vec<f64>,
}

/// Generate the Chapter 7 closed-loop thermal-dose fixture.
///
/// The fixed-power and underdrive traces are deterministic ramp-and-hold
/// references. The feedback trace models controller overshoot followed by
/// damped convergence, with deterministic seed-controlled MR-thermometry jitter.
/// CEM43 integration delegates directly to Asclepius.
///
/// # Errors
///
/// Returns [`KwaversError::InvalidInput`] when the step count, timestep, or temperatures violate
/// the fixture's finite physical domain, or propagates the CEM43 integration failure.
pub fn closed_loop_cem43_fixture(
    n_steps: usize,
    dt_s: f64,
    body_temperature_c: f64,
    target_temperature_c: f64,
    seed: u64,
) -> KwaversResult<ClosedLoopCem43Fixture> {
    if n_steps == 0 {
        return Err(KwaversError::InvalidInput(
            "n_steps must be positive".to_string(),
        ));
    }
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(KwaversError::InvalidInput(
            "dt_s must be finite and positive".to_string(),
        ));
    }
    if !(body_temperature_c.is_finite() && target_temperature_c.is_finite()) {
        return Err(KwaversError::InvalidInput(
            "temperatures must be finite".to_string(),
        ));
    }
    if target_temperature_c <= body_temperature_c {
        return Err(KwaversError::InvalidInput(
            "target_temperature_c must exceed body_temperature_c".to_string(),
        ));
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let steps: Vec<f64> = (0..n_steps).map(|i| i as f64).collect();
    let time_s: Vec<f64> = steps.iter().map(|&step| step * dt_s).collect();

    let fixed_temperature_c: Vec<f64> = steps
        .iter()
        .map(|&step| {
            if step < 30.0 {
                body_temperature_c + (target_temperature_c - body_temperature_c) * step / 30.0
            } else {
                target_temperature_c
            }
        })
        .collect();

    let feedback_temperature_c: Vec<f64> = steps
        .iter()
        .map(|&step| {
            if step < 20.0 {
                body_temperature_c
                    + (target_temperature_c + 10.0 - body_temperature_c) * step / 20.0
            } else {
                target_temperature_c
                    + 5.0 * (-0.15 * (step - 20.0)).exp()
                    + 2.0 * sample_standard_normal(&mut rng)
            }
        })
        .collect();

    let underdrive_temperature_c: Vec<f64> = steps
        .iter()
        .map(|&step| {
            if step < 40.0 {
                body_temperature_c + (56.0 - body_temperature_c) * step / 40.0
            } else {
                56.0
            }
        })
        .collect();

    let cumulative = |temperatures_c: &[f64]| -> KwaversResult<Vec<f64>> {
        let observation = TemperatureSamples::new(
            temperatures_c.iter().copied().map(|temperature_c| {
                ThermodynamicTemperature::from_base(temperature_c + KELVIN_OFFSET_C)
            }),
            Time::from_base(dt_s),
        )
        .map_err(|source| {
            KwaversError::InvalidInput(format!("invalid CEM43 fixture step: {source}"))
        })?;
        let mut exposure = vec![EquivalentExposure::zero(); temperatures_c.len()];
        Cem43::canonical()
            .cumulative_into(observation, &mut exposure)
            .map_err(|source| {
                KwaversError::InvalidInput(format!("invalid CEM43 fixture observation: {source}"))
            })?;
        Ok(exposure
            .into_iter()
            .map(|value| value.get().into_base() / SECONDS_PER_MINUTE)
            .collect())
    };
    let fixed_cem43_min = cumulative(&fixed_temperature_c)?;
    let feedback_cem43_min = cumulative(&feedback_temperature_c)?;
    let underdrive_cem43_min = cumulative(&underdrive_temperature_c)?;

    Ok(ClosedLoopCem43Fixture {
        time_s,
        fixed_temperature_c,
        feedback_temperature_c,
        underdrive_temperature_c,
        fixed_cem43_min,
        feedback_cem43_min,
        underdrive_cem43_min,
    })
}

fn sample_standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = rng.r#gen::<f64>().clamp(f64::MIN_POSITIVE, 1.0);
    let u2 = rng.r#gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// FDA ISPTA.3 output limit.
///
/// ```text
/// ISPTA.3 ≤ 720 mW/cm²
/// ```
///
/// # Reference
/// FDA, *Marketing Clearance of Diagnostic Ultrasound Systems and
/// Transducers*, Table 3.
#[inline]
pub fn fda_ispta_limit_mw_cm2() -> f64 {
    720.0
}

/// FDA ISPPA.3 output limit.
///
/// ```text
/// ISPPA.3 ≤ 190 W/cm²
/// ```
///
/// # Reference
/// FDA, *Marketing Clearance of Diagnostic Ultrasound Systems and
/// Transducers*, Table 3.
#[inline]
pub fn fda_isppa_limit_w_cm2() -> f64 {
    190.0
}

#[cfg(test)]
mod tests;
