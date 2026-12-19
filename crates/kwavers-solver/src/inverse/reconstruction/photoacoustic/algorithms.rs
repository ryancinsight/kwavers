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
use super::linear_algebra::PhotoacousticLinearSolver;
use super::report::PhotoacousticSolveReport;
use super::time_of_flight::{record_length, volume_from_voxels, TimeOfFlight};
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
    /// Fourier domain reconstruction on axis-aligned planar sensor geometry
    /// (heuristic: 2D ramp kernel and x-only angular spectrum; not a reference
    /// 3D inversion). Nonplanar and oblique geometries are refused.
    FourierDomain,
    /// Iterative reconstruction (SIRT/ART/OSEM)
    Iterative {
        algorithm: IterativeAlgorithm,
        /// Sweep budget; the sweeps stop earlier once the last sweep changed
        /// the image by at most `1e-8` of its norm (see
        /// [`PhotoacousticReconstructor::iterative_reconstruction_with_report`]).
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
        let grid = self.grid_of_size(grid_size)?;
        self.universal_on_grid(
            sensor_data,
            sensor_positions,
            &grid,
            Acquisition::from_si(sound_speed, sampling_frequency, 0.0),
            TraceLayout::TimeSensor,
        )
    }

    /// Reconstruction grid of `grid_size` voxels at the configured physical
    /// spacing, origin at zero.
    fn grid_of_size(&self, grid_size: [usize; 3]) -> KwaversResult<Grid> {
        let [nx, ny, nz] = grid_size;
        let [dx, dy, dz] = self.config.grid_spacing;
        Grid::new(nx, ny, nz, dx, dy, dz)
            .map_err(|_| KwaversError::InvalidInput("invalid PA reconstruction grid".to_owned()))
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

    /// Filtered back-projection algorithm for a time-major pressure record.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn filtered_back_projection(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<Array3<f64>> {
        let grid = self.grid_of_size(self.config.grid_size)?;
        self.filtered_on_grid(sensor_data, sensor_positions, &grid)
    }

    pub(super) fn filtered_on_grid(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        super::validate_time_major_record(sensor_data, sensor_positions)?;
        let filtered_data = self
            .filters
            .apply_fbp_filter(&sensor_data.to_contiguous())?;

        // The FBP filter already supplies its own spectral weighting. Do not
        // silently compose it with the universal pressure-derivative operator.
        let mut volume = project_points(
            grid,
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

    /// Time reversal reconstruction for a time-major pressure record.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn time_reversal_reconstruction(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        let (nx, ny, nz) = grid.dimensions();
        let time_reversal = PhotoacousticTimeReversal::new(
            [nx, ny, nz],
            self.config.sound_speed,
            self.config.sampling_frequency,
            sensor_data.shape()[0],
        );

        time_reversal.reconstruct(sensor_data, sensor_positions, grid)
    }

    /// Fourier domain heuristic for a time-major pressure record and an
    /// axis-aligned planar sensor array.
    /// # Errors
    /// Invalid input, or unsupported geometry (see the algorithm variant).
    ///
    pub fn fourier_domain_reconstruction(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<Array3<f64>> {
        let grid = self.grid_of_size(self.config.grid_size)?;
        self.fourier_on_grid(sensor_data, sensor_positions, &grid)
    }

    pub(super) fn fourier_on_grid(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        // The legacy spectrum has no translated-image phase convention.
        if grid.origin != [0.0; 3] {
            return Err(KwaversError::FeatureNotAvailable(
                "FourierDomain heuristic requires a zero-origin reconstruction grid".to_owned(),
            ));
        }
        let (nx, ny, nz) = grid.dimensions();
        let (dx, dy, dz) = grid.spacing();
        let fourier = FourierReconstructor::new(
            [nx, ny, nz],
            [dx, dy, dz],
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
        self.iterative_reconstruction_with_report(sensor_data, sensor_positions, grid_size)
            .map(|(image, _)| image)
    }

    /// [`Self::iterative_reconstruction`] with its convergence report.
    ///
    /// The sweeps stop early, as `Converged`, once the last sweep changed the
    /// image by at most `1e-8` of its norm; otherwise the image after the
    /// configured number of sweeps is returned with `MaxIterations`, so
    /// iteration-limited estimates stay available and distinguishable from
    /// converged ones. The criterion bounds the last step, not the distance
    /// to the fixed point, which for a sweep contracting at rate `ρ` can be
    /// up to `ρ/(1 − ρ)` times larger (about 30× at the `ρ ≈ 0.97` seen on
    /// photoacoustic SIRT).
    ///
    /// # Errors
    /// As [`Self::iterative_reconstruction`].
    pub fn iterative_reconstruction_with_report(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
        grid_size: [usize; 3],
    ) -> KwaversResult<(Array3<f64>, PhotoacousticSolveReport)> {
        let grid = self.grid_of_size(grid_size)?;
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
    /// Solves the shared time-of-flight model on the configured physical grid
    /// for the time-major (`[n_time, n_sensors]`) pressure record. The report is
    /// `None` for the unregularized path: bounded small systems retain the
    /// direct 1%-cutoff truncated SVD; larger systems use converged sparse
    /// least squares (LSQR), which is not a hard spectral truncation.
    /// The TV path returns its latest finite image after convergence, budget
    /// exhaustion, or stalled descent.
    /// Inspect the termination to distinguish these outcomes.
    ///
    /// # Errors
    /// Returns an error if the record does not match the sensors, or the grid,
    /// sampling or solver is invalid.
    pub fn model_based_reconstruction_with_report(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<(Array3<f64>, Option<PhotoacousticSolveReport>)> {
        let grid = self.grid_of_size(self.config.grid_size)?;
        self.model_based_on_grid(
            sensor_data,
            TraceLayout::TimeSensor,
            sensor_positions,
            &grid,
        )
    }

    pub(super) fn model_based_on_grid(
        &self,
        sensor_data: ArrayView2<f64>,
        layout: TraceLayout,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
    ) -> KwaversResult<(Array3<f64>, Option<PhotoacousticSolveReport>)> {
        if !self.config.regularization_parameter.is_finite()
            || self.config.regularization_parameter < 0.0
        {
            return Err(KwaversError::InvalidInput(
                "PA model-based regularization must be finite and nonnegative".to_owned(),
            ));
        }
        let (forward_model, b) = TimeOfFlight {
            grid,
            sensors: sensor_positions,
            sound_speed: self.config.sound_speed,
            sampling_frequency: self.config.sampling_frequency,
            n_time: record_length(sensor_data, layout),
        }
        .linear_problem(sensor_data, layout)?;
        let (nx, ny, nz) = grid.dimensions();

        let (solution, report) = if self.config.regularization_parameter > 0.0 {
            // Total Variation regularization for edge preservation.
            let (image, report) = self.linear_solver.solve_sparse_tv_regularized(
                &forward_model,
                b.view(),
                self.config.regularization_parameter,
                [nx, ny, nz],
            )?;
            (image, Some(report))
        } else {
            let image = self.linear_solver.solve_unregularized(forward_model, &b)?;
            (image, None)
        };
        Ok((volume_from_voxels(grid, &solution)?, report))
    }
}
