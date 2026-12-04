//! Shared helpers for solver dispatch.
//!
//! Contains utilities used across multiple per-solver dispatch modules:
//! recording mode parsing, data trimming, and common utilities.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_receiver::recorder::config::RecordingMode;
use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};
use leto::SliceArg;

/// Check the wavelength against the coarsest spacing used by the solver.
/// # Errors
///
/// Returns an error for an invalid drive frequency or insufficient sampling.
pub(crate) fn validate_frequency_sampling(
    solver: &str,
    frequency_hz: f64,
    sound_speed_m_s: f64,
    max_spacing_m: f64,
    min_points_per_wavelength: f64,
) -> KwaversResult<()> {
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "{solver} frequency must be finite and positive; got {frequency_hz} Hz"
        )));
    }

    let points_per_wavelength = (sound_speed_m_s / frequency_hz) / max_spacing_m;
    if !points_per_wavelength.is_finite() || points_per_wavelength < min_points_per_wavelength {
        return Err(KwaversError::InvalidInput(format!(
            "{solver} requires at least {min_points_per_wavelength} points per wavelength; got {points_per_wavelength:.3} at {frequency_hz} Hz with {max_spacing_m} m spacing"
        )));
    }
    Ok(())
}

// ── Recording mode helpers ────────────────────────────────────────────────────

/// Convert user-facing recording mode strings into a `SensorRecordSpec`.
pub(crate) fn record_modes_to_spec(modes: &[String]) -> SensorRecordSpec {
    let mut fields = vec![SensorRecordField::Pressure];
    for s in modes {
        match s.as_str() {
            "p" => {}
            "p_max" => fields.push(SensorRecordField::PressureMax),
            "p_min" => fields.push(SensorRecordField::PressureMin),
            "p_rms" => fields.push(SensorRecordField::PressureRms),
            "p_final" => fields.push(SensorRecordField::PressureFinal),
            "all" => {
                fields.push(SensorRecordField::PressureMax);
                fields.push(SensorRecordField::PressureMin);
                fields.push(SensorRecordField::PressureRms);
                fields.push(SensorRecordField::PressureFinal);
            }
            "ux" => fields.push(SensorRecordField::VelocityX),
            "uy" => fields.push(SensorRecordField::VelocityY),
            "uz" => fields.push(SensorRecordField::VelocityZ),
            "ux_max" => fields.push(SensorRecordField::VelocityMaxX),
            "uy_max" => fields.push(SensorRecordField::VelocityMaxY),
            "uz_max" => fields.push(SensorRecordField::VelocityMaxZ),
            "ux_min" => fields.push(SensorRecordField::VelocityMinX),
            "uy_min" => fields.push(SensorRecordField::VelocityMinY),
            "uz_min" => fields.push(SensorRecordField::VelocityMinZ),
            "ux_rms" => fields.push(SensorRecordField::VelocityRmsX),
            "uy_rms" => fields.push(SensorRecordField::VelocityRmsY),
            "uz_rms" => fields.push(SensorRecordField::VelocityRmsZ),
            "ux_non_staggered" => fields.push(SensorRecordField::VelocityNonStaggeredX),
            "uy_non_staggered" => fields.push(SensorRecordField::VelocityNonStaggeredY),
            "uz_non_staggered" => fields.push(SensorRecordField::VelocityNonStaggeredZ),
            "Ix" => fields.push(SensorRecordField::IntensityX),
            "Iy" => fields.push(SensorRecordField::IntensityY),
            "Iz" => fields.push(SensorRecordField::IntensityZ),
            "I_avg_x" => fields.push(SensorRecordField::IntensityAvgX),
            "I_avg_y" => fields.push(SensorRecordField::IntensityAvgY),
            "I_avg_z" => fields.push(SensorRecordField::IntensityAvgZ),
            _ => {}
        }
    }
    SensorRecordSpec::from_fields(&fields)
}

/// Convert user-facing recording mode strings into `RecordingMode` variants
/// (used by the simpler FDTD recorder path).
pub(crate) fn recording_modes_from_strings(modes: &[String]) -> Vec<RecordingMode> {
    modes
        .iter()
        .filter_map(|s| match s.as_str() {
            "p_max" => Some(RecordingMode::MaxPressure),
            "p_min" => Some(RecordingMode::MinPressure),
            "p_rms" => Some(RecordingMode::RmsPressure),
            "p_final" => Some(RecordingMode::FinalPressure),
            "all" => Some(RecordingMode::AllStatistics),
            _ => None,
        })
        .collect()
}

// ── Data trimming helpers ─────────────────────────────────────────────────────

/// Trim the initial recorder sample (record-start offset) from owned data.
pub(crate) fn trim_initial_recorder_sample(
    recorded_data: leto::Array2<f64>,
    time_steps: usize,
    record_start_index: usize,
) -> leto::Array2<f64> {
    let start = record_start_index.max(1).min(time_steps);
    let skip = start.saturating_sub(1);
    if recorded_data.shape()[1] > time_steps {
        recorded_data
            .slice_with::<2>(&[
                SliceArg::All,
                SliceArg::Range {
                    start: Some(skip as isize),
                    end: Some(time_steps as isize),
                    step: 1,
                },
            ])
            .expect("invariant: valid recorder-trim slice bounds")
            .to_contiguous()
    } else {
        recorded_data
            .slice_with::<2>(&[
                SliceArg::All,
                SliceArg::Range {
                    start: Some(skip as isize),
                    end: None,
                    step: 1,
                },
            ])
            .expect("invariant: valid recorder-trim slice bounds")
            .to_contiguous()
    }
}

/// The record of a request without sensors: no rows, and the columns the same
/// request with a sensor records.
pub(crate) fn empty_sensor_record(
    time_steps: usize,
    record_start_index: usize,
) -> leto::Array2<f64> {
    trim_initial_recorder_sample(
        leto::Array2::zeros([0, time_steps]),
        time_steps,
        record_start_index,
    )
}

/// Trim the initial recorder sample (record-start offset) from a view.
pub(crate) fn trim_initial_recorder_view(
    recorded_data: leto::ArrayView2<'_, f64>,
    time_steps: usize,
    record_start_index: usize,
) -> leto::Array2<f64> {
    let start = record_start_index.max(1).min(time_steps);
    let skip = start.saturating_sub(1);
    if recorded_data.shape()[1] > time_steps {
        recorded_data
            .slice_with::<2>(&[
                SliceArg::All,
                SliceArg::Range {
                    start: Some(skip as isize),
                    end: Some(time_steps as isize),
                    step: 1,
                },
            ])
            .expect("invariant: valid recorder-trim slice bounds")
            .to_contiguous()
    } else {
        recorded_data
            .slice_with::<2>(&[
                SliceArg::All,
                SliceArg::Range {
                    start: Some(skip as isize),
                    end: None,
                    step: 1,
                },
            ])
            .expect("invariant: valid recorder-trim slice bounds")
            .to_contiguous()
    }
}

// ── Utility ───────────────────────────────────────────────────────────────────

/// Return the next power of two ≥ `n`.
pub(crate) fn next_pow2(n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    let mut p = 1;
    while p < n {
        p <<= 1;
    }
    p
}
