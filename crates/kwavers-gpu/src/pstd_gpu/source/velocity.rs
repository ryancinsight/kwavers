//! X-velocity-source schedule assembly shared by GPU PSTD entry points.
//!
//! The schedule scales each signal row by the one shared `2·c₀·Δt/Δx`
//! quotient — the same quotient the CPU solver applies, so the providers
//! agree without normalisation.

use super::source_mode_uses_kspace_correction;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_source::{
    collect_grid_source_points, velocity_source_scale, GridSource, GridVelocityTone,
};

/// Velocity-source payload ready for one GPU PSTD batch.
///
/// `indices` are row-major grid positions. `signals` is source-major with
/// exactly `time_steps` values for each index, already scaled for the GPU
/// velocity update. `uses_kspace_correction` selects the matching shader
/// source term.
#[derive(Debug)]
pub struct PstdVelocitySourceSchedule {
    /// Row-major x-velocity-source positions in the simulation grid.
    pub indices: Vec<u32>,
    /// Source-major, GPU-representable velocity drive samples.
    pub signals: Vec<f32>,
    /// Whether the additive source uses the k-space correction factor.
    pub uses_kspace_correction: bool,
}

enum VelocityRows<'a> {
    Dense(&'a leto::Array3<f64>),
    Tone(&'a GridVelocityTone),
}

/// Prepared X-velocity drive for bounded native GPU source uploads.
///
/// Holds the geometry and local propagation factors, but no temporal matrix
/// of its own. The input's lifetime covers every submitted batch.
pub struct GpuVelocityDrive<'a> {
    pub(in crate::pstd_gpu) indices: Vec<u32>,
    pub(in crate::pstd_gpu) uses_correction: bool,
    rows: VelocityRows<'a>,
    scales: Vec<f64>,
    pub(in crate::pstd_gpu) dt: f64,
}

impl GpuVelocityDrive<'_> {
    pub(in crate::pstd_gpu) fn fill(
        &self,
        output: &mut [f32],
        stride: usize,
        steps: std::ops::Range<usize>,
    ) -> KwaversResult<()> {
        debug_assert_eq!(output.len(), self.indices.len() * stride);
        output.fill(0.0);
        let scaled = |row, step, value: f64| {
            if value.is_finite() && value.abs() <= f64::from(f32::MAX) {
                Ok(value as f32)
            } else {
                Err(KwaversError::InvalidInput(format!(
                    "GPU PSTD velocity source row {row}, step {step} is not representable as finite f32"
                )))
            }
        };
        match self.rows {
            VelocityRows::Dense(signal) => {
                if stride == 0 {
                    return Ok(());
                }
                let [_, signal_rows, nt] = signal.shape();
                for (row, dst) in output.chunks_exact_mut(stride).enumerate() {
                    let input = if signal_rows == 1 { 0 } else { row };
                    for (sample, step) in dst
                        .iter_mut()
                        .zip(steps.clone().take_while(|&step| step < nt))
                    {
                        *sample = scaled(row, step, self.scales[row] * signal[[0, input, step]])?;
                    }
                }
            }
            VelocityRows::Tone(tone) => {
                use aequitas::systems::si::quantities::Time;
                for (local, step) in steps.enumerate() {
                    if let Some(frame) = tone.frame(step, Time::from_base(step as f64 * self.dt))? {
                        for (row, &scale) in self.scales.iter().enumerate() {
                            output[row * stride + local] =
                                scaled(row, step, scale * frame.row(row)[0])?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

pub(in crate::pstd_gpu) fn prepare_gpu_velocity_drive<'a>(
    grid: &Grid,
    source: &'a GridSource,
    c0: &[f32],
    dt: f64,
    time_steps: usize,
) -> KwaversResult<Option<GpuVelocityDrive<'a>>> {
    let invalid = KwaversError::InvalidInput;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(invalid(format!(
            "GPU PSTD velocity requires finite positive dt; got {dt}"
        )));
    }
    let shape = [grid.nx, grid.ny, grid.nz];
    let total = grid
        .nx
        .checked_mul(grid.ny)
        .and_then(|n| n.checked_mul(grid.nz))
        .ok_or_else(|| invalid(format!("GPU PSTD grid shape overflows usize: {shape:?}")))?;
    if c0.len() != total {
        return Err(invalid(format!(
            "GPU PSTD sound-speed field has {} cells; expected {total}",
            c0.len()
        )));
    }

    let (points, rows) = match (&source.u_tone, &source.u_mask, &source.u_signal) {
        (None, None, None) => return Ok(None),
        (Some(tone), None, None) => {
            if tone.shape() != shape {
                return Err(invalid(format!(
                    "GPU PSTD velocity tone shape {:?} does not match grid {shape:?}",
                    tone.shape()
                )));
            }
            if tone.has_transverse_drive() {
                return Err(invalid(
                    "GPU PSTD only supports X velocity excitation; Y and Z must be zero".to_owned(),
                ));
            }
            tone.validate_clock(
                aequitas::systems::si::quantities::Time::from_base(dt),
                time_steps,
            )?;
            (tone.points().collect(), VelocityRows::Tone(tone))
        }
        (None, Some(mask), Some(signal)) => {
            if mask.shape() != shape {
                return Err(invalid(format!(
                    "GPU PSTD velocity mask shape {:?} does not match grid {shape:?}",
                    mask.shape()
                )));
            }
            let [components, signal_rows, steps] = signal.shape();
            if components != 1 && components != 3 {
                return Err(invalid(format!("GPU PSTD expects one X velocity component or three XYZ components; got {components}")));
            }
            let points = collect_grid_source_points(mask);
            let count = points.len();
            if count == 0 || (signal_rows != 1 && signal_rows != count) {
                return Err(invalid(format!("GPU PSTD velocity signal has {signal_rows} rows for {count} active mask cells; expected a nonempty mask and 1 or {count} rows")));
            }
            for component in 1..components {
                for row in 0..signal_rows {
                    for step in 0..steps.min(time_steps) {
                        if signal[[component, row, step]] != 0.0 {
                            return Err(invalid("GPU PSTD only supports X velocity excitation; Y and Z must be zero".to_owned()));
                        }
                    }
                }
            }
            (points, VelocityRows::Dense(signal))
        }
        _ => return Err(invalid(
            "GPU PSTD requires either a velocity tone or a paired dense velocity mask and signal"
                .to_owned(),
        )),
    };
    let uses_correction = source_mode_uses_kspace_correction(source.u_mode, "velocity")?;
    let mut indices = Vec::with_capacity(points.len());
    let mut scales = Vec::with_capacity(points.len());
    for (row, (i, j, k, weight)) in points.into_iter().enumerate() {
        let flat = (i * grid.ny + j) * grid.nz + k;
        if !weight.is_finite() {
            return Err(invalid(
                "GPU PSTD velocity mask weights must be finite".to_owned(),
            ));
        }
        let speed = f64::from(c0[flat]);
        let scale = velocity_source_scale(speed, dt, grid.dx, source.u_mode) * weight;
        if !(scale.is_finite() && speed.is_finite() && speed > 0.0) {
            return Err(invalid(format!(
                "invalid GPU velocity source scale at {flat}"
            )));
        }
        if let VelocityRows::Tone(tone) = rows {
            if scale.abs() * tone.row_amplitude_bounds(row)[0] > f64::from(f32::MAX) {
                return Err(invalid(format!(
                    "scaled GPU velocity tone exceeds finite f32 at {flat}"
                )));
            }
        }
        let index = u32::try_from(flat)
            .map_err(|_| invalid(format!("GPU PSTD velocity source index {flat} exceeds u32")))?;
        indices.push(index);
        scales.push(scale);
    }
    Ok(Some(GpuVelocityDrive {
        indices,
        uses_correction,
        rows,
        scales,
        dt,
    }))
}

/// Materialize a complete scaled schedule for callers that explicitly need it.
/// Normal GPU PSTD runs use the bounded drive directly instead.
///
/// # Errors
/// Returns an error for incompatible geometry, unsupported modes, invalid
/// coefficients or samples, or allocation failure.
pub fn prepare_pstd_velocity_source(
    grid: &Grid,
    source: &GridSource,
    sound_speed: &[f32],
    dt: f64,
    time_steps: usize,
) -> KwaversResult<PstdVelocitySourceSchedule> {
    let drive = prepare_gpu_velocity_drive(grid, source, sound_speed, dt, time_steps)?;
    let Some(drive) = drive else {
        return Ok(PstdVelocitySourceSchedule {
            indices: Vec::new(),
            signals: Vec::new(),
            uses_kspace_correction: false,
        });
    };
    let signal_len = drive.indices.len().checked_mul(time_steps).ok_or_else(|| {
        KwaversError::InvalidInput("GPU PSTD velocity-source shape overflows usize".to_owned())
    })?;
    let mut signals = Vec::new();
    signals.try_reserve_exact(signal_len).map_err(|_| {
        KwaversError::InvalidInput("cannot allocate GPU PSTD velocity-source schedule".to_owned())
    })?;
    signals.resize(signal_len, 0.0);
    drive.fill(&mut signals, time_steps, 0..time_steps)?;
    Ok(PstdVelocitySourceSchedule {
        indices: drive.indices,
        signals,
        uses_kspace_correction: drive.uses_correction,
    })
}

#[cfg(test)]
mod tests {
    use super::prepare_pstd_velocity_source;
    use kwavers_grid::Grid;
    use kwavers_source::{GridSource, SourceMode};
    use leto::Array3;

    fn velocity_source(mask: Vec<f64>, signal_rows: Vec<f64>, mode: SourceMode) -> GridSource {
        let rows = signal_rows.len() / 2;
        GridSource {
            u_mask: Some(
                Array3::from_shape_vec([4, 1, 1], mask).expect("mask storage matches the grid"),
            ),
            u_signal: Some(
                Array3::from_shape_vec([1, rows, 2], signal_rows)
                    .expect("signal rows match source cells"),
            ),
            u_mode: mode,
            ..GridSource::new_empty()
        }
    }

    #[test]
    fn velocity_schedule_applies_the_shared_two_c_dt_dx_scale() {
        let grid = Grid::new(4, 1, 1, 2.0e-3, 1.0e-3, 1.0e-3).expect("four-cell grid is valid");
        let source = velocity_source(
            vec![0.0, 1.0, 0.0, 1.0],
            vec![3.0, 5.0, 7.0, 11.0],
            SourceMode::AdditiveNoCorrection,
        );
        let schedule = prepare_pstd_velocity_source(&grid, &source, &[1500.0f32; 4], 1e-7, 2)
            .expect("valid schedule");
        assert_eq!(schedule.indices, vec![1, 3]);
        assert!(!schedule.uses_kspace_correction);
        // 2·1500·1e-7/2e-3 = 0.15 exactly.
        let expected = [3.0 * 0.15, 5.0 * 0.15, 7.0 * 0.15, 11.0 * 0.15];
        for (index, &value) in schedule.signals.iter().enumerate() {
            assert_eq!(value, expected[index] as f32, "sample {index}");
        }
    }

    #[test]
    fn source_rows_follow_fortran_coordinates_and_keep_signed_weights() {
        let grid = Grid::new(2, 1, 2, 2e-3, 1e-3, 1e-3).unwrap();
        let mut mask = Array3::<f64>::zeros([2, 1, 2]);
        mask[[1, 0, 0]] = 0.25;
        mask[[0, 0, 1]] = -0.5;
        let mut signal = Array3::<f64>::zeros([3, 2, 2]);
        signal[[0, 0, 0]] = 3.0;
        signal[[0, 1, 1]] = 11.0;
        let source = GridSource {
            u_mask: Some(mask),
            u_signal: Some(signal),
            u_mode: SourceMode::AdditiveNoCorrection,
            ..GridSource::new_empty()
        };
        // Different local c0 and onset on each point expose a row swap,
        // ignored mask weights and accidental use of an averaged medium.
        let result = prepare_pstd_velocity_source(
            &grid,
            &source,
            &[1400.0, 1800.0, 1200.0, 1500.0],
            1e-7,
            3,
        )
        .unwrap();
        assert_eq!(result.indices, [2, 1]);
        let expected = [0.09_f32, 0.0, 0.0, 0.0, -0.99, 0.0];
        assert_eq!(result.signals.len(), expected.len());
        for (actual, expected) in result.signals.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-7, "{actual} != {expected}");
        }
    }

    #[test]
    fn same_cell_count_is_not_the_same_mask_shape() {
        let grid = Grid::new(2, 1, 2, 2e-3, 1e-3, 1e-3).unwrap();
        let source = velocity_source(
            vec![0.0, 1.0, 0.0, 0.0],
            vec![3.0, 5.0],
            SourceMode::Additive,
        );
        let error = prepare_pstd_velocity_source(&grid, &source, &[1500.0; 4], 1e-7, 2)
            .expect_err("the mask axes do not match the grid");
        assert!(error.to_string().contains("shape"));
    }

    #[test]
    fn active_transverse_component_is_not_silently_discarded() {
        let grid = Grid::new(4, 1, 1, 1e-3, 1e-3, 1e-3).unwrap();
        let mut source = velocity_source(
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0],
            SourceMode::Additive,
        );
        let mut signal = Array3::<f64>::zeros([3, 1, 2]);
        signal[[2, 0, 1]] = 0.125;
        source.u_signal = Some(signal);
        let error = prepare_pstd_velocity_source(&grid, &source, &[1500.0; 4], 1e-7, 2)
            .expect_err("GPU only injects the X component");
        assert!(error.to_string().contains("only supports X"));
    }

    #[test]
    fn nonfinite_weights_are_rejected_even_before_the_waveform_starts() {
        let grid = Grid::new(4, 1, 1, 1e-3, 1e-3, 1e-3).unwrap();
        let source = velocity_source(
            vec![f64::NAN, 0.0, 0.0, 0.0],
            vec![0.0, 0.0],
            SourceMode::Additive,
        );
        let error = prepare_pstd_velocity_source(&grid, &source, &[1500.0; 4], 1e-7, 0)
            .expect_err("a nonfinite weight does not describe a valid source");
        assert!(error.to_string().contains("weights must be finite"));
    }

    #[test]
    fn late_tone_window_uses_absolute_phase_and_zeroes_unused_samples() {
        use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
        use kwavers_source::{GridVelocityTone, VelocityTonePoint};

        let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0).unwrap();
        let tone = GridVelocityTone::new(
            &grid,
            Frequency::from_base(0.25),
            999_997..999_999,
            [VelocityTonePoint {
                position: [1, 0, 0],
                weight: Dimensionless::from_base(-0.5),
                amplitude: [2.0, 0.0, 0.0].map(Velocity::from_base),
                phase: [Angle::from_base(0.0); 3],
            }],
        )
        .unwrap();
        let source = GridSource {
            u_tone: Some(tone),
            u_mode: SourceMode::AdditiveNoCorrection,
            ..GridSource::default()
        };
        let drive = super::prepare_gpu_velocity_drive(&grid, &source, &[1.0; 2], 1.0, 1_000_000)
            .unwrap()
            .unwrap();
        let mut tail = [99.0; 32];
        drive.fill(&mut tail, 32, 999_997..1_000_000).unwrap();
        assert!((tail[0] + 2.0).abs() < 1e-6);
        assert!(tail[1].abs() < 1e-6);
        assert!(tail[2..].iter().all(|&value| value == 0.0));
    }

    #[test]
    fn velocity_tone_rejects_unrepresentable_scale_before_building_a_window() {
        use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
        use kwavers_source::{GridVelocityTone, VelocityTonePoint};
        let grid = Grid::new(4, 1, 1, 1e-3, 1e-3, 1e-3).unwrap();
        let tone = GridVelocityTone::new(
            &grid,
            Frequency::from_base(1.0),
            31..34,
            [VelocityTonePoint {
                position: [1, 0, 0],
                weight: Dimensionless::from_base(1.0),
                amplitude: [1e40, 0.0, 0.0].map(Velocity::from_base),
                phase: [Angle::from_base(std::f64::consts::FRAC_PI_2); 3],
            }],
        )
        .unwrap();
        let source = GridSource {
            u_tone: Some(tone),
            u_mode: SourceMode::AdditiveNoCorrection,
            ..GridSource::new_empty()
        };
        let error = prepare_pstd_velocity_source(&grid, &source, &[1500.0; 4], 1e-7, 34)
            .expect_err("GPU source coefficient envelope exceeds f32");
        assert!(error.to_string().contains("exceeds finite f32"));
    }

    #[test]
    fn velocity_schedule_rejects_dirichlet_like_pressure() {
        let grid = Grid::new(4, 1, 1, 1e-3, 1e-3, 1e-3).expect("four-cell grid is valid");
        let source = velocity_source(
            vec![1.0, 0.0, 0.0, 0.0],
            vec![1.0, 2.0],
            SourceMode::Dirichlet,
        );
        let error = prepare_pstd_velocity_source(&grid, &source, &[1500.0f32; 4], 1e-7, 2)
            .expect_err("Dirichlet velocity is unsupported");
        assert!(error.to_string().contains("Dirichlet"));
    }

    #[test]
    fn empty_velocity_source_is_a_lossless_schedule() {
        let grid = Grid::new(4, 1, 1, 1e-3, 1e-3, 1e-3).expect("four-cell grid is valid");
        let schedule =
            prepare_pstd_velocity_source(&grid, &GridSource::new_empty(), &[1500.0f32; 4], 1e-7, 2)
                .expect("empty schedule");
        assert!(schedule.indices.is_empty());
        assert!(schedule.signals.is_empty());
        assert!(!schedule.uses_kspace_correction);
    }
}
