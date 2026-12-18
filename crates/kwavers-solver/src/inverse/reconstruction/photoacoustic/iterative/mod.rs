//! Iterative reconstruction methods for photoacoustic imaging.
//!
//! Implements SIRT (Gilbert 1972), ART (Kaczmarz row projections, Gordon et
//! al. 1970) and OSEM on the time-resolved system `y = A x` of the shared
//! time-of-flight model, one row per (time sample, sensor).
//! References: Kak & Slaney (1988) "Principles of Computerized Tomographic Imaging".

mod iterations;

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::{Array1, Array3, ArrayView2};

use super::super::ubp::TraceLayout;
use super::time_of_flight::{record_length, volume_from_voxels, TimeOfFlight};

use super::algorithms::PhotoacousticAlgorithm;
use super::config::ReconstructionPhotoacousticConfig;

/// Iterative reconstruction algorithm selector.
#[derive(Debug, Clone)]
pub enum IterativeAlgorithm {
    /// Simultaneous Iterative Reconstruction Technique.
    SIRT,
    /// Algebraic Reconstruction Technique.
    ART,
    /// Ordered Subset Expectation Maximization.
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
    /// then runs the selected algorithm for `self.iterations` steps, applying
    /// regularization after each step.
    /// # Errors
    /// - Returns [`Err`] for a record that does not match the sensors, or an
    ///   invalid grid or sampling.
    ///
    pub fn reconstruct(
        &self,
        sensor_data: ArrayView2<f64>,
        layout: TraceLayout,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        let (system_matrix, y) = TimeOfFlight {
            grid,
            sensors: sensor_positions,
            sound_speed: self.sound_speed,
            sampling_frequency: self.sampling_frequency,
            n_time: record_length(sensor_data, layout),
        }
        .linear_problem(sensor_data, layout)?;
        let mut x = Array1::zeros(system_matrix.shape()[1]);

        for _iter in 0..self.iterations {
            match &self.algorithm {
                IterativeAlgorithm::SIRT => {
                    x = self.sirt_iteration(&system_matrix, &x, &y)?;
                }
                IterativeAlgorithm::ART => {
                    self.art_iteration(&system_matrix, &mut x, &y)?;
                }
                IterativeAlgorithm::OSEM { subsets } => {
                    Self::osem_iteration(&system_matrix, &mut x, &y, *subsets)?;
                }
            }

            if self.regularization_parameter > 0.0 {
                self.apply_regularization(&mut x)?;
            }
        }

        volume_from_voxels(grid, &x)
    }

    /// Convert linear voxel index to (i, j, k) 3-D index.
    ///
    /// Row-major order: k varies fastest, i slowest.
    pub(super) fn linear_to_3d_index(idx: usize, grid_size: [usize; 3]) -> (usize, usize, usize) {
        let k = idx % grid_size[2];
        let j = (idx / grid_size[2]) % grid_size[1];
        let i = idx / (grid_size[1] * grid_size[2]);
        (i, j, k)
    }
}
