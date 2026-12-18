//! Core photoacoustic reconstruction algorithms
//!
//! This module implements the main reconstruction algorithms for
//! photoacoustic imaging.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::Array3 as LetoArray3;
use leto::{Array3, ArrayView2};

use super::super::ubp::{
    project_points, Acquisition, ApproximateWeight, ProjectionTerm, TraceLayout,
};
use super::config::ReconstructionPhotoacousticConfig;
use super::filters::Filters;
use super::fourier::FourierReconstructor;
use super::iterative::{IterativeAlgorithm, IterativeMethods};
use super::linear_algebra::{PhotoacousticLinearSolver, PhotoacousticTvReport};
use super::reconstruction_ops::Utils;
use super::time_reversal::PhotoacousticTimeReversal;

/// Photoacoustic reconstruction algorithms
#[derive(Debug, Clone)]
pub enum PhotoacousticAlgorithm {
    /// Universal back-projection
    UniversalBackProjection,
    /// Filtered back-projection with Hilbert transform
    FilteredBackProjection,
    /// Time reversal reconstruction
    PhotoacousticTimeReversal,
    /// Fourier domain reconstruction
    FourierDomain,
    /// Iterative reconstruction (SIRT/ART)
    Iterative {
        algorithm: IterativeAlgorithm,
        iterations: usize,
        relaxation_factor: f64,
    },
    /// Model-based reconstruction
    ModelBased,
}

/// Main photoacoustic reconstructor
#[derive(Debug)]
pub struct PhotoacousticReconstructor {
    pub(crate) config: ReconstructionPhotoacousticConfig,
    filters: Filters,
    pub(super) iterative: IterativeMethods,
    linear_solver: PhotoacousticLinearSolver,
}

impl PhotoacousticReconstructor {
    /// Create a new photoacoustic reconstructor
    #[must_use]
    pub fn new(config: ReconstructionPhotoacousticConfig) -> Self {
        Self {
            filters: Filters::new(&config),
            iterative: IterativeMethods::new(&config),
            linear_solver: PhotoacousticLinearSolver::new(),
            config,
        }
    }

    /// Approximate position-only UBP from time-major signed pressure.
    ///
    /// Reference: Xu & Wang (2005) Physical Review E 71, 016706
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn universal_back_projection(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid_size: [usize; 3],
        sound_speed: f64,
        sampling_frequency: f64,
    ) -> KwaversResult<Array3<f64>> {
        let mut reconstruction = self.universal_back_projection_volume(
            sensor_data,
            sensor_positions,
            grid_size,
            sound_speed,
            sampling_frequency,
        )?;

        // Apply reconstruction filter if configured
        if self.config.regularization_parameter > 0.0 {
            reconstruction = self.filters.apply_reconstruction_filter(&reconstruction)?;
        }

        Ok(reconstruction)
    }

    /// Approximate position-only UBP producing a Leto-owned volume.
    ///
    /// This is the native producer used by consumers that have already migrated
    /// their volume surface to Leto.
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn universal_back_projection_leto(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid_size: [usize; 3],
        sound_speed: f64,
        sampling_frequency: f64,
    ) -> KwaversResult<LetoArray3<f64>> {
        if self.config.regularization_parameter > 0.0 {
            return Err(KwaversError::InvalidInput(
                "Leto universal back-projection requires a Leto-native reconstruction filter"
                    .to_owned(),
            ));
        }

        self.universal_back_projection_volume(
            sensor_data,
            sensor_positions,
            grid_size,
            sound_speed,
            sampling_frequency,
        )
    }

    fn universal_back_projection_volume(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid_size: [usize; 3],
        sound_speed: f64,
        sampling_frequency: f64,
    ) -> KwaversResult<Array3<f64>> {
        let [dx, dy, dz] = self.config.grid_spacing;
        let [nx, ny, nz] = grid_size;
        let grid = Grid::new(nx, ny, nz, dx, dy, dz)
            .map_err(|_| KwaversError::InvalidInput("invalid PA reconstruction grid".to_owned()))?;
        self.universal_on_grid(
            sensor_data,
            sensor_positions,
            &grid,
            Acquisition::from_si(sound_speed, sampling_frequency, 0.0),
            TraceLayout::TimeSensor,
        )
    }

    pub(super) fn regularize_ubp(&self, volume: Array3<f64>) -> KwaversResult<Array3<f64>> {
        if self.config.regularization_parameter > 0.0 {
            self.filters.apply_reconstruction_filter(&volume)
        } else {
            Ok(volume)
        }
    }

    pub(super) fn universal_on_grid(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
        acquisition: Acquisition,
        layout: TraceLayout,
    ) -> KwaversResult<Array3<f64>> {
        if self.config.envelope_detection {
            return Err(KwaversError::InvalidInput(
                "UBP requires signed pressure, not its envelope".to_owned(),
            ));
        }
        if let Some(bandpass) = self.config.bandpass_filter {
            // The existing PA filter consumes time-major input.
            let processed = match layout {
                TraceLayout::TimeSensor => sensor_data.to_contiguous(),
                TraceLayout::SensorTime => {
                    let [ns, nt] = sensor_data.shape();
                    let mut transposed = leto::Array2::zeros([nt, ns]);
                    for s in 0..ns {
                        for t in 0..nt {
                            transposed[[t, s]] = sensor_data[[s, t]];
                        }
                    }
                    transposed
                }
            };
            let processed = self.filters.apply_bandpass_filter(
                &processed,
                bandpass,
                acquisition
                    .sampling_frequency
                    .in_unit::<aequitas::systems::si::units::Hertz>(),
            )?;
            project_points(
                grid,
                processed.view(),
                TraceLayout::TimeSensor,
                sensor_positions,
                acquisition,
                ApproximateWeight::Uniform,
                ProjectionTerm::Universal,
            )
        } else {
            project_points(
                grid,
                sensor_data,
                layout,
                sensor_positions,
                acquisition,
                ApproximateWeight::Uniform,
                ProjectionTerm::Universal,
            )
        }
    }

    /// Filtered back-projection algorithm
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn filtered_back_projection(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<Array3<f64>> {
        // Apply FBP filter
        let filtered_data = self
            .filters
            .apply_fbp_filter(&sensor_data.to_contiguous())?;

        // The FBP filter already supplies its own spectral weighting. Do not
        // silently compose it with the universal pressure-derivative operator.
        let [nx, ny, nz] = self.config.grid_size;
        let [dx, dy, dz] = self.config.grid_spacing;
        let grid = Grid::new(nx, ny, nz, dx, dy, dz)
            .map_err(|_| KwaversError::InvalidInput("invalid PA reconstruction grid".to_owned()))?;
        let mut volume = project_points(
            &grid,
            filtered_data.view(),
            TraceLayout::TimeSensor,
            sensor_positions,
            Acquisition::from_si(self.config.sound_speed, self.config.sampling_frequency, 0.0),
            ApproximateWeight::Uniform,
            ProjectionTerm::Pressure,
        )?;
        if self.config.regularization_parameter > 0.0 {
            volume = self.filters.apply_reconstruction_filter(&volume)?;
        }
        Ok(volume)
    }

    /// Time reversal reconstruction
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn time_reversal_reconstruction(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        // Use proper k-space time reversal implementation
        let time_reversal = PhotoacousticTimeReversal::new(
            self.config.grid_size,
            self.config.sound_speed,
            self.config.sampling_frequency,
            sensor_data.shape()[0],
        );

        time_reversal.reconstruct(sensor_data, sensor_positions, grid)
    }

    /// Fourier domain reconstruction
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn fourier_domain_reconstruction(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<Array3<f64>> {
        let fourier = FourierReconstructor::new(
            self.config.grid_size,
            self.config.grid_spacing,
            self.config.sound_speed,
            self.config.sampling_frequency,
        );

        fourier.reconstruct(sensor_data, sensor_positions)
    }

    /// Iterative reconstruction using SIRT/ART/OSEM of a time-major
    /// (`[n_time, n_sensors]`) pressure record on `grid_size` voxels at the
    /// configured spacing, through the shared time-of-flight model.
    /// # Errors
    /// - Returns [`Err`] for a record that does not match the sensors, or an
    ///   invalid grid or sampling.
    ///
    pub fn iterative_reconstruction(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid_size: [usize; 3],
    ) -> KwaversResult<Array3<f64>> {
        let [nx, ny, nz] = grid_size;
        let [dx, dy, dz] = self.config.grid_spacing;
        let grid = Grid::new(nx, ny, nz, dx, dy, dz)
            .map_err(|_| KwaversError::InvalidInput("invalid PA reconstruction grid".to_owned()))?;
        self.iterative.reconstruct(
            sensor_data,
            TraceLayout::TimeSensor,
            sensor_positions,
            &grid,
        )
    }

    /// Model-based reconstruction returning the latest image estimate.
    ///
    /// TV reconstructions may exhaust their iteration budget. Use
    /// [`Self::model_based_reconstruction_with_report`] to distinguish that
    /// outcome from convergence.
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    pub fn model_based_reconstruction(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<Array3<f64>> {
        self.model_based_reconstruction_with_report(sensor_data, sensor_positions)
            .map(|(image, _)| image)
    }

    /// Model-based reconstruction with a TV convergence report.
    ///
    /// The report is `None` for the direct truncated-SVD path. The TV path
    /// returns its latest finite image after convergence, budget exhaustion,
    /// or stalled descent. Inspect the termination to distinguish these outcomes.
    ///
    /// # Errors
    /// Returns an error if the input, forward model or solver is invalid.
    ///
    /// # Panics
    /// Panics if the sensor view is not contiguous.
    pub fn model_based_reconstruction_with_report(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<(Array3<f64>, Option<PhotoacousticTvReport>)> {
        // Build forward model
        let forward_model = Utils::build_forward_model(
            sensor_positions,
            self.config.grid_size,
            self.config.sound_speed,
            self.config.sampling_frequency,
        )?;

        // Flatten sensor data
        let b_slice = sensor_data
            .as_slice()
            .expect("invariant: sensor data view is contiguous");
        let b_layout = leto::Layout::<1>::c_contiguous([b_slice.len()])
            .expect("invariant: 1-D contiguous layout for sensor-data length");
        let b = leto::ArrayView1::new(b_layout, b_slice);

        // Solve using robust linear algebra with regularization
        let (solution, report) = if self.config.regularization_parameter > 0.0 {
            // Use Total Variation regularization for better edge preservation
            let (image, report) = self.linear_solver.solve_tv_regularized(
                &forward_model,
                b,
                self.config.regularization_parameter,
                self.config.grid_size,
            )?;
            (image, Some(report))
        } else {
            // Use truncated SVD for unregularized case
            (
                PhotoacousticLinearSolver::solve_truncated_svd(
                    &forward_model,
                    b,
                    0.01, // Truncation threshold
                )?,
                None,
            )
        };

        // Reshape to 3D
        let [nx, ny, nz] = self.config.grid_size;
        let mut reconstruction = Array3::zeros((nx, ny, nz));
        for (idx, val) in solution.iter().enumerate() {
            let k = idx % nz;
            let j = (idx / nz) % ny;
            let i = idx / (ny * nz);
            if i < nx && j < ny && k < nz {
                reconstruction[[i, j, k]] = *val;
            }
        }

        Ok((reconstruction, report))
    }
}
