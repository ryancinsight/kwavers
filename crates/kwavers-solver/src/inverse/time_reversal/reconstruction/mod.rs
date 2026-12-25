//! Reconstruction Algorithm Module
//!
//! Core time-reversal reconstruction implementation.

use crate::plugin_based::PluginBasedSolver;
use crate::workspace::inplace_ops::apply_inplace;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_receiver::recorder::Recorder;
use kwavers_source::{Source, TimeVaryingSource};
use leto::{Array2, Array3};
use log::{debug, info};
use std::collections::HashMap;
use std::sync::Arc;

use super::{
    config::TimeReversalConfig,
    processing::{apply_spatial_window, AmplitudeCorrector, FrequencyFilter},
    validation::InputValidator,
};

/// Time-reversal reconstructor
#[derive(Debug)]
pub struct TimeReversalReconstructor {
    config: TimeReversalConfig,
    frequency_filter: FrequencyFilter,
    amplitude_corrector: AmplitudeCorrector,
}

impl TimeReversalReconstructor {
    /// Create a new time-reversal reconstructor
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(config: TimeReversalConfig) -> KwaversResult<Self> {
        config.validate()?;

        Ok(Self {
            frequency_filter: FrequencyFilter::new(),
            amplitude_corrector: AmplitudeCorrector::new(config.max_amplification),
            config,
        })
    }

    /// Perform time-reversal reconstruction
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn reconstruct(
        &mut self,
        pressure_data: &Array2<f64>,
        sensor_indices: &[(usize, usize, usize)],
        grid: &Grid,
        solver: &mut PluginBasedSolver,
        recorder: &mut Recorder,
        frequency: f64,
    ) -> KwaversResult<Array3<f64>> {
        info!("Starting time-reversal reconstruction");

        // Validate inputs
        InputValidator::validate_sensor_data(pressure_data, sensor_indices, grid)?;
        InputValidator::validate_grid_dimensions(grid)?;

        // Prepare time-reversed signals
        let medium = solver.medium().clone();
        let reversed_signals = self.prepare_reversed_signals(
            pressure_data,
            sensor_indices,
            grid,
            solver.time().dt,
            &medium,
            frequency,
        )?;

        // Initialize reconstruction field and previous iterate for convergence checks.
        let mut reconstruction = Array3::<f64>::zeros((grid.nx, grid.ny, grid.nz));
        let mut previous_iteration: Option<Array3<f64>> = None;

        // Perform reconstruction iterations
        for iteration in 0..self.config.iterations {
            debug!(
                "Time-reversal iteration {}/{}",
                iteration + 1,
                self.config.iterations
            );

            // Apply time-reversed signals as sources
            Self::apply_reversed_sources(&reversed_signals, solver, sensor_indices, grid)?;

            // Propagate backwards in time
            let iteration_result =
                Self::propagate_backwards(grid, solver, recorder, frequency, &reversed_signals)?;

            // Accumulate reconstruction
            leto_ops::zip_mut_with(
                reconstruction.view_mut(),
                &iteration_result.view(),
                |a, b| *a += *b,
            )
            .expect("invariant: reconstruction and iteration result shapes asserted equal");

            // Check convergence between consecutive iteration results (not running sum).
            if self.config.iterations > 1 {
                if let Some(ref prev) = previous_iteration {
                    let convergence = Self::check_convergence(&iteration_result, prev)?;
                    if convergence < self.config.tolerance {
                        info!("Converged after {} iterations", iteration + 1);
                        break;
                    }
                }
                previous_iteration = Some(iteration_result);
            }
        }

        // Apply post-processing
        let reconstruction = self.post_process(reconstruction, grid)?;

        info!("Time-reversal reconstruction completed");
        Ok(reconstruction)
    }

    /// Prepare time-reversed signals
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn prepare_reversed_signals(
        &mut self,
        pressure_data: &Array2<f64>,
        sensor_indices: &[(usize, usize, usize)],
        grid: &Grid,
        dt: f64,
        medium: &Arc<dyn Medium>,
        frequency: f64,
    ) -> KwaversResult<HashMap<usize, Vec<f64>>> {
        let mut reversed_signals = HashMap::new();
        for (sensor_idx, &(i, j, k)) in sensor_indices.iter().enumerate() {
            // Get signal for this sensor
            let signal_row = pressure_data
                .index_axis::<1>(0, sensor_idx)
                .expect("invariant: sensor index within pressure data axis 0");
            let mut signal = signal_row.iter().cloned().collect::<Vec<_>>();

            // Apply amplitude correction on the forward time axis (before reversing)
            // so travel distance d = c₀ · i · dt matches the actual arrival time.
            if self.config.amplitude_correction {
                let (x, y, z) = grid.indices_to_coordinates(i, j, k);
                let position_meters = (x, y, z);

                signal = self.amplitude_corrector.apply_correction(
                    signal,
                    dt,
                    medium,
                    grid,
                    frequency,
                    [position_meters.0, position_meters.1, position_meters.2],
                    self.config.absorption_compensation,
                )?;
            }

            // Reverse the signal in time
            signal.reverse();

            // Apply phase conjugation if enabled
            if self.config.phase_conjugation {
                signal = Self::apply_phase_conjugation(signal)?;
            }

            // Apply frequency filter if configured
            if self.config.apply_frequency_filter {
                if let Some(freq_range) = self.config.frequency_range {
                    signal =
                        self.frequency_filter
                            .bandpass(&signal, dt, freq_range.0, freq_range.1)?;
                }
            }

            // Apply dispersion correction if configured
            if self.config.dispersion_correction {
                signal = self.amplitude_corrector.apply_dispersion_correction(
                    signal,
                    dt,
                    medium,
                    grid,
                    self.config.reference_sound_speed,
                )?;
            }

            reversed_signals.insert(sensor_idx, signal);
        }

        debug!("Prepared {} reversed signals", (reversed_signals.len()));
        Ok(reversed_signals)
    }

    /// Apply phase conjugation to a signal
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_phase_conjugation(signal: Vec<f64>) -> KwaversResult<Vec<f64>> {
        // For real signals, phase conjugation in time domain is just time reversal
        // which is already done. For complex processing, we would conjugate here.
        Ok(signal)
    }

    /// Apply reversed sources to the solver
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn apply_reversed_sources(
        reversed_signals: &HashMap<usize, Vec<f64>>,
        solver: &mut PluginBasedSolver,
        sensor_indices: &[(usize, usize, usize)],
        _grid: &Grid,
    ) -> KwaversResult<()> {
        // Clear existing sources, zero accumulated fields, and reset the solver
        // step counter so TimeVaryingSource replays from t = 0 on a clean state
        // on every iteration (#1437).
        solver.clear_sources();
        solver.field_registry_mut().clear_fields();
        solver.reset_step();

        // Create a time-varying source for each sensor
        let mut sources: Vec<Box<dyn Source>> = Vec::new();

        for (sensor_idx, &(i, j, k)) in sensor_indices.iter().enumerate() {
            if let Some(signal) = reversed_signals.get(&sensor_idx) {
                // Using grid indices as position for TimeVaryingSource
                let position_indices = (i, j, k);

                // Create time-varying source with reversed signal
                let source =
                    TimeVaryingSource::new(position_indices, signal.clone(), solver.time().dt);
                sources.push(Box::new(source));

                debug!(
                    "Added reversed source for sensor {} at indices {:?}",
                    sensor_idx, position_indices
                );
            }
        }

        // Add all sources to the solver
        for source in sources {
            solver.add_source(source)?;
        }

        Ok(())
    }

    /// Propagate backwards in time
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn propagate_backwards(
        _grid: &Grid,
        solver: &mut PluginBasedSolver,
        _recorder: &mut Recorder,
        _frequency: f64,
        reversed_signals: &HashMap<usize, Vec<f64>>,
    ) -> KwaversResult<Array3<f64>> {
        // Determine propagation time from signal length
        let max_signal_length = reversed_signals
            .values()
            .map(std::vec::Vec::len)
            .max()
            .unwrap_or(0);

        let propagation_steps = max_signal_length;

        // Run solver for backward propagation
        for step in 0..propagation_steps {
            solver.step()?;

            // Record at intervals if needed
            if step % 10 == 0 {
                // Recording disabled: Solver API returns Array4<f64> but recorder expects HashMap<UnifiedFieldType, Array3>
                // Future: Unified field interface for solver/recorder compatibility (Sprint 123+)
                // recorder.record(solver.fields(), solver.time().current)?;
            }
        }

        // Extract the reconstruction field (typically maximum pressure)
        let pressure_field = solver
            .get_field(kwavers_field::mapping::UnifiedFieldType::Pressure)
            .ok_or_else(|| {
                kwavers_core::error::KwaversError::Validation(
                    kwavers_core::error::ValidationError::FieldValidation {
                        field: "pressure_field".to_owned(),
                        value: "missing".to_owned(),
                        constraint: "pressure field not found in solver".to_owned(),
                    },
                )
            })?;
        Ok(pressure_field)
    }

    /// Check convergence between iterations
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn check_convergence(current: &Array3<f64>, previous: &Array3<f64>) -> KwaversResult<f64> {
        let diff = current - previous;
        let norm_diff = diff.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let norm_current = current.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if norm_current > 0.0 {
            Ok(norm_diff / norm_current)
        } else {
            Ok(0.0)
        }
    }

    /// Post-process the reconstruction
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn post_process(
        &self,
        mut reconstruction: Array3<f64>,
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        // Apply spatial windowing if configured
        if self.config.spatial_windowing {
            reconstruction = apply_spatial_window(reconstruction, grid, 0.1)?;
        }

        // Normalize the reconstruction
        let max_val = reconstruction.iter().map(|&x| x.abs()).fold(0.0, f64::max);

        if max_val > 0.0 {
            apply_inplace(&mut reconstruction, |x| x / max_val);
        }

        Ok(reconstruction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_process_normalizes_reconstruction_by_max_abs_value() {
        let reconstructor = TimeReversalReconstructor::new(TimeReversalConfig::default()).unwrap();
        let grid = Grid::new(2, 2, 1, 1.0, 1.0, 1.0).unwrap();
        let reconstruction = Array3::from_shape_vec([2, 2, 1], vec![-2.0, 1.0, 4.0, 0.0]).unwrap();

        let normalized = reconstructor.post_process(reconstruction, &grid).unwrap();

        assert_eq!(normalized[[0, 0, 0]], -0.5);
        assert_eq!(normalized[[0, 1, 0]], 0.25);
        assert_eq!(normalized[[1, 0, 0]], 1.0);
        assert_eq!(normalized[[1, 1, 0]], 0.0);
    }

    #[test]
    fn check_convergence_returns_zero_for_identical_iterates() {
        let a = Array3::from_shape_vec([2, 2, 1], vec![1.0, -2.0, 3.0, 0.5]).unwrap();
        let b = a.clone();
        let diff = TimeReversalReconstructor::check_convergence(&a, &b).unwrap();
        assert_eq!(diff, 0.0);

        let c = Array3::from_shape_vec([2, 2, 1], vec![2.0, -4.0, 6.0, 1.0]).unwrap();
        let diff_half = TimeReversalReconstructor::check_convergence(&c, &a).unwrap();
        assert!((diff_half - 0.5).abs() < 1e-12);
    }

    #[test]
    fn apply_reversed_sources_clears_fields_and_resets_step() {
        use kwavers_boundary::DomainPMLBoundary;
        use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        use kwavers_core::time::Time;
        use kwavers_medium::homogeneous::HomogeneousMedium;
        use kwavers_signal::SineWave;
        use kwavers_source::PointSource;

        let grid = Grid::new(24, 24, 24, 1.0, 1.0, 1.0).unwrap();
        let time = Time::new(0.001, 10);
        let medium = Arc::new(HomogeneousMedium::from_minimal(
            SOUND_SPEED_WATER_SIM,
            1000.0,
            &grid,
        ));
        let boundary = Box::new(DomainPMLBoundary::new(Default::default()).unwrap());
        let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
        let source = Box::new(PointSource::new((12.0, 12.0, 12.0), signal));

        let mut solver = PluginBasedSolver::new(grid.clone(), time, medium, boundary, source);
        solver
            .field_registry_mut()
            .register_field(kwavers_field::mapping::UnifiedFieldType::Pressure)
            .unwrap();
        solver.field_registry_mut().build().unwrap();
        solver
            .field_registry_mut()
            .get_field_mut(kwavers_field::mapping::UnifiedFieldType::Pressure)
            .unwrap()
            .fill(42.0);
        solver.step().unwrap();
        assert_eq!(solver.current_step(), 1);

        let mut reversed_signals = HashMap::new();
        reversed_signals.insert(0, vec![1.0, 0.5, 0.0]);
        let sensor_indices = [(12, 12, 12)];
        TimeReversalReconstructor::apply_reversed_sources(
            &reversed_signals,
            &mut solver,
            &sensor_indices,
            &grid,
        )
        .unwrap();

        assert_eq!(solver.current_step(), 0);
        let pressure = solver
            .get_field(kwavers_field::mapping::UnifiedFieldType::Pressure)
            .unwrap();
        assert!(
            pressure.iter().all(|&p| p == 0.0),
            "expected zeroed pressure field after apply_reversed_sources"
        );
    }
}
