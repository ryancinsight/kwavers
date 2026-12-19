//! Iterative reconstruction methods for photoacoustic imaging.
//!
//! Implements SIRT (Gilbert 1972), ART (Kaczmarz row projections, Gordon et
//! al. 1970) and OSEM on the time-resolved system `y = A x` of the shared
//! time-of-flight model, one row per (time sample, sensor).
//! References: Kak & Slaney (1988) "Principles of Computerized Tomographic Imaging".

mod iterations;

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::{Array3, ArrayView2};

use super::super::ubp::TraceLayout;
use super::time_of_flight::{record_length, volume_from_voxels, TimeOfFlight};

use super::algorithms::PhotoacousticAlgorithm;
use super::config::ReconstructionPhotoacousticConfig;
use iterations::IterationWorkspace;

/// Iterative reconstruction algorithm selector.
#[derive(Debug, Clone)]
pub enum IterativeAlgorithm {
    /// Simultaneous Iterative Reconstruction Technique.
    SIRT,
    /// Algebraic Reconstruction Technique.
    ART,
    /// Ordered Subset Expectation Maximization on nonnegative integrated data.
    /// Each subset contains complete traces of interleaved sensors.
    OSEM { subsets: usize },
}

/// Iterative reconstruction methods handler.
#[derive(Debug)]
pub struct IterativeMethods {
    pub(super) algorithm: IterativeAlgorithm,
    pub(super) iterations: usize,
    pub(super) relaxation_factor: f64,
    pub(super) regularization_parameter: f64,
    pub(super) sound_speed: f64,
    pub(super) sampling_frequency: f64,
}

impl IterativeMethods {
    /// Create new iterative methods handler from photoacoustic config.
    pub fn new(config: &ReconstructionPhotoacousticConfig) -> Self {
        let (algorithm, iterations, relaxation_factor) =
            if let PhotoacousticAlgorithm::Iterative {
                algorithm,
                iterations,
                relaxation_factor,
            } = &config.algorithm
            {
                (algorithm.clone(), *iterations, *relaxation_factor)
            } else {
                (IterativeAlgorithm::SIRT, 50, 0.5)
            };

        Self {
            algorithm,
            iterations,
            relaxation_factor,
            regularization_parameter: config.regularization_parameter,
            sound_speed: config.sound_speed,
            sampling_frequency: config.sampling_frequency,
        }
    }

    /// Perform iterative reconstruction of a pressure record in `layout`.
    ///
    /// Builds the time-of-flight system on `grid` (physical spacing and origin),
    /// then runs the selected algorithm for `self.iterations` sweeps, applying
    /// the rank-generic Neumann smoothness gradient after each sweep.
    /// Relaxation applies to SIRT and ART, not multiplicative OSEM.
    /// # Errors
    /// - Returns [`Err`] for a record that does not match the sensors, or an
    ///   invalid grid, sampling, relaxation, regularization or OSEM subset/data
    ///   contract.
    ///
    pub fn reconstruct(
        &self,
        sensor_data: ArrayView2<f64>,
        layout: TraceLayout,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        if !self.regularization_parameter.is_finite() || self.regularization_parameter < 0.0 {
            return Err(KwaversError::InvalidInput(
                "photoacoustic regularization must be finite and nonnegative".to_owned(),
            ));
        }
        let valid_relaxation = self.relaxation_factor > 0.0 && self.relaxation_factor < 2.0;
        if !matches!(self.algorithm, IterativeAlgorithm::OSEM { .. }) && !valid_relaxation {
            return Err(KwaversError::InvalidInput(
                "photoacoustic SIRT/ART relaxation must lie in (0, 2)".to_owned(),
            ));
        }
        if let IterativeAlgorithm::OSEM { subsets } = &self.algorithm {
            if *subsets == 0 || *subsets > sensor_positions.len() {
                return Err(KwaversError::InvalidInput(
                    "photoacoustic OSEM needs between one and n_sensors subsets".to_owned(),
                ));
            }
        }
        let (operator, y) = TimeOfFlight {
            grid,
            sensors: sensor_positions,
            sound_speed: self.sound_speed,
            sampling_frequency: self.sampling_frequency,
            n_time: record_length(sensor_data, layout),
        }
        .linear_problem(sensor_data, layout)?;
        let mut workspace = IterationWorkspace::new(
            &self.algorithm,
            &operator,
            &y,
            sensor_positions.len(),
        )?;
        let mut x = workspace.initial_estimate();
        for _ in 0..self.iterations {
            workspace.step(&operator, &mut x, &y, self.relaxation_factor)?;
            self.apply_regularization(&mut x, grid)?;
        }

        volume_from_voxels(grid, &x)
    }
}
