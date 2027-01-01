//! Simulation run request/response types.
//!
//! These types are shared between the runner dispatch and per-solver modules.

use leto::Array3 as NdArray3;

use crate::configs::{
    HelmholtzConfig, NonlinearConfig, PmlConfig, PoroelasticConfig, ThermalConfig,
};
use kwavers_grid::Grid;
use kwavers_medium::traits::Medium as MediumTrait;
use kwavers_receiver::recorder::pressure_statistics::SampledStatistics;
use kwavers_receiver::recorder::simple::SensorRecorder;
use kwavers_solver::config::{FftBackend, SolverType};
use kwavers_solver::forward::fdtd::config::KSpaceCorrectionMode;
use kwavers_solver::forward::pstd::config::CompatibilityMode;
use kwavers_solver::forward::pstd::extensions::ElasticPstdVelocitySource;
use kwavers_source::GridSource;
use leto::Array3 as LetoArray3;

// ============================================================================
// Full-grid statistics
// ============================================================================

/// Full-grid pressure statistics bundle: (p_max, p_min, p_rms, p_final).
pub type FullGridStats = Option<(
    LetoArray3<f64>,
    LetoArray3<f64>,
    LetoArray3<f64>,
    LetoArray3<f64>,
)>;

/// Extract full-grid `(p_max, p_min, p_rms, p_final)` from a recorder.
pub fn extract_full_grid_stats(recorder: &SensorRecorder) -> FullGridStats {
    let stats = recorder.full_pressure_statistics()?;
    Some((
        stats.get_p_max().clone(),
        stats.get_p_min().clone(),
        stats.p_rms(),
        stats.get_p_final().clone(),
    ))
}

// ============================================================================
// Simulation run result
// ============================================================================

/// Bundle returned by every solver run function.
#[derive(Debug)]
pub struct SimulationRunResult {
    /// Pressure time series at sensor positions: `(n_sensors, time_steps)`.
    ///
    /// A PSTD or FDTD request without sensors yields `n_sensors = 0` (see
    /// [`SimulationRunRequest::sensor_mask`]).
    /// BEM, Helmholtz and Rayleigh–Sommerfeld return one magnitude column
    /// with shape `(n_sensors, 1)`, including `(0, 1)` for no sensors.
    pub sensor_data: leto::Array2<f64>,
    /// Pressure spatial statistics (p_max/min/rms/final sampled at sensors).
    pub stats: Option<SampledStatistics>,
    /// Staggered ux time series at sensor positions: `(n_sensors, time_steps)`.
    pub ux_data: Option<leto::Array2<f64>>,
    /// Staggered uy time series at sensor positions.
    pub uy_data: Option<leto::Array2<f64>>,
    /// Staggered uz time series at sensor positions.
    pub uz_data: Option<leto::Array2<f64>>,
    /// Acoustic x-intensity time series at sensor positions.
    pub ix_data: Option<leto::Array2<f64>>,
    /// Acoustic y-intensity time series at sensor positions.
    pub iy_data: Option<leto::Array2<f64>>,
    /// Acoustic z-intensity time series at sensor positions.
    pub iz_data: Option<leto::Array2<f64>>,
    /// Time-averaged x-intensity at sensor positions.
    pub i_avg_x: Option<leto::Array1<f64>>,
    /// Time-averaged y-intensity at sensor positions.
    pub i_avg_y: Option<leto::Array1<f64>>,
    /// Time-averaged z-intensity at sensor positions.
    pub i_avg_z: Option<leto::Array1<f64>>,
    /// Per-component velocity statistics sampled at sensor positions.
    pub velocity_stats:
        Option<kwavers_receiver::recorder::velocity_statistics::PartialSampledVelocityStats>,
    /// Full-grid pressure-statistics field.
    pub full_grid_stats: FullGridStats,
    /// Final temperature field in kelvin. `None` for acoustic-only runs.
    pub thermal_temperature: Option<NdArray3<f64>>,
    /// CEM43 thermal dose field in minutes.
    pub thermal_dose: Option<NdArray3<f64>>,
}

// ============================================================================
// Simulation run request
// ============================================================================

/// All parameters needed to dispatch and run a simulation.
#[allow(clippy::too_many_arguments)]
#[derive(Debug)]
pub struct SimulationRunRequest<'a> {
    pub grid: &'a Grid,
    pub medium: &'a dyn MediumTrait,
    pub time_steps: usize,
    pub dt: f64,
    pub solver_type: SolverType,
    pub fft_backend: FftBackend,
    pub pml: Option<&'a PmlConfig>,
    pub helmholtz: Option<&'a HelmholtzConfig>,
    pub nonlinear: Option<&'a NonlinearConfig>,
    pub thermal: Option<&'a ThermalConfig>,
    pub poroelastic: Option<&'a PoroelasticConfig>,
    pub compatibility_mode: CompatibilityMode,
    pub kspace_correction: KSpaceCorrectionMode,
    pub axisymmetric: bool,

    pub grid_source: GridSource,
    /// Boolean grid mask selecting recording points. Each `true` selects one point.
    ///
    /// When [`Self::transducer_ordered_indices`] is `None`, an absent mask
    /// (`None`) or a grid-shaped mask with all entries `false` requests no
    /// sensors. Both PSTD backends and the FDTD dispatch accept this
    /// configuration and return [`SimulationRunResult::sensor_data`] with
    /// shape `(0, steps)`, where `steps` is `time_steps` less the samples
    /// `record_start_index` skips.
    pub sensor_mask: Option<NdArray3<bool>>,
    /// Explicitly ordered `(x, y, z)` sensor grid indices.
    ///
    /// On Leto PSTD, `Some(indices)` takes precedence over [`Self::sensor_mask`]
    /// when selecting recording points. The pressure record has one row per
    /// index, in the supplied order. An empty list selects zero points.
    /// Leto PSTD rejects explicit ordering when external PML padding is active.
    ///
    /// FDTD also gives explicit indices precedence, including an empty list.
    /// It validates every index against the grid. The pressure record keeps
    /// this row order when whole-grid statistics are also requested.
    ///
    /// Hephaestus PSTD rejects any `Some` value with
    /// [`kwavers_core::error::KwaversError::FeatureNotAvailable`].
    pub transducer_ordered_indices: Option<Vec<(usize, usize, usize)>>,
    /// Optional per-sensor 2D k-space directivity profiles (k-Wave `kSensorDirectivity`).
    ///
    /// When `Some(profiles)`, `profiles.len()` must match the active sensor count
    /// and the simulation must use a 2D grid (`nz == 1`) with the Leto PSTD solver.
    /// Other solvers and 3D grids reject any `Some` value with
    /// [`kwavers_core::error::KwaversError::FeatureNotAvailable`].
    pub sensor_directivity: Option<Vec<kwavers_receiver::SensorDirectivity>>,
    pub record_modes: Vec<String>,
    pub record_start_index: usize,
    pub transducers_for_rs: &'a [kwavers_transducer::array_2d::TransducerArray2D],
    /// ElasticPSTD velocity source (mask + per-axis signals + injection mode).
    pub elastic_velocity_source: Option<ElasticPstdVelocitySource>,
    /// ElasticPSTD initial-displacement IVP axis (0=x, 1=y, 2=z). When set, the
    /// `grid_source.p0` field is interpreted as the initial displacement along
    /// this axis and seeds the initial stress (σ = λ(∇·u)I + μ(∇u + ∇uᵀ)).
    pub elastic_ivp_axis: Option<usize>,
}
