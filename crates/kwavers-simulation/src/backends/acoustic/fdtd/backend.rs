//! `FdtdBackend` struct definition and construction.

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_physics::acoustics::mechanics::acoustic_wave::AcousticSpatialOrder;
use kwavers_solver::forward::fdtd::{FdtdConfig, FdtdSolver, KSpaceCorrectionMode};
use kwavers_source::GridSource;

/// FDTD solver backend adapter.
///
/// Wraps the low-level `FdtdSolver` to provide the `AcousticSolverBackend`
/// interface required by simulation orchestration.
///
/// ## CFL Time Step
///
/// `dt = 0.5 * dx_min / (c_max * √3)`  (conservative, below 3D stability limit 1/√3)
#[derive(Debug)]
pub struct FdtdBackend {
    /// Underlying FDTD solver.
    pub(super) solver: FdtdSolver,
    /// Current simulation time (s).
    pub(super) current_time: f64,
    /// Cached grid dimensions (nx, ny, nz).
    pub(super) grid_dims: (usize, usize, usize),
}

impl FdtdBackend {
    /// Create a new FDTD backend.
    ///
    /// Configures the solver with CFL-stable time step, PML absorbing boundaries,
    /// and the specified spatial accuracy order.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new(
        grid: &Grid,
        medium: &dyn Medium,
        spatial_order: AcousticSpatialOrder,
    ) -> KwaversResult<Self> {
        let c_max = Self::estimate_max_sound_speed(medium, grid)?;
        let dx_min = grid.dx.min(grid.dy).min(grid.dz);
        let dt = Self::compute_stable_timestep(dx_min, c_max);

        let spatial_order_value = match spatial_order {
            AcousticSpatialOrder::Second => 2,
            AcousticSpatialOrder::Fourth => 4,
            AcousticSpatialOrder::Sixth => 6,
        };

        let config = FdtdConfig {
            // Lossless: this path does not configure a power-law medium.
            absorption: kwavers_solver::forward::fdtd::config::FdtdAbsorption::Lossless,
            spatial_order: spatial_order_value,
            staggered_grid: true,
            cfl_factor: 0.5,
            subgridding: false,
            subgrid_factor: 2,
            enable_gpu_acceleration: false,
            enable_nonlinear: false,
            kspace_correction: KSpaceCorrectionMode::None,
            nt: 1,
            dt,
            sensor_mask: None,
            geometry: Default::default(),
            ..Default::default()
        };

        let source = GridSource::new_empty();
        let solver = FdtdSolver::new(config, grid, medium, source)?;

        let backend = Self {
            solver,
            current_time: 0.0,
            grid_dims: (grid.nx, grid.ny, grid.nz),
        };
        Ok(backend)
    }

    /// Compute a CFL-stable FDTD time step.
    ///
    /// `dt = CFL_safety * dx / (c_max * √3)` with `CFL_safety = 0.5`.
    pub(crate) fn compute_stable_timestep(dx: f64, c_max: f64) -> f64 {
        const CFL_SAFETY_FACTOR: f64 = 0.5;
        const SQRT_3: f64 = 1.732050807568877;
        CFL_SAFETY_FACTOR * dx / (c_max * SQRT_3)
    }

    /// Find the validated maximum sound speed over the full simulation grid.
    ///
    /// Uses the same samples and reduction as solver construction, including
    /// procedural media, without materializing another full-grid field.
    ///
    /// # Errors
    /// Rejects empty grids and any non-finite or non-positive sound speed.
    pub(crate) fn estimate_max_sound_speed(medium: &dyn Medium, grid: &Grid) -> KwaversResult<f64> {
        kwavers_medium::reference_sound_speed(medium, grid)
    }
}
