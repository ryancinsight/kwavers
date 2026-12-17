//! Plugin adapter wrapping the correct complex-field [`KZKSolver`] for the
//! [`Plugin`](crate::plugin::Plugin) trait system.
//!
//! The [`KZKSolver`] is a parabolic beam-propagation solver that advances
//! through z-planes using Strang operator splitting.  This adapter runs the
//! full z-propagation on the first [`crate::plugin::Plugin::update`] call and
//! serves cached z-slices thereafter, matching the therapy `execution.rs`
//! pattern where the entire volume is computed before per-plane readout.
//!
//! # Coordinate mapping
//!
//! The therapy frame uses axial = x (`grid.nx`), transverse = (y, z).
//! The KZK solver uses axial = z, transverse = (x, y).  The adapter remaps:
//!
//! | KZK field | Therapy field |
//! |-----------|---------------|
//! | `nx`      | `grid.ny`     |
//! | `ny`      | `grid.nz`     |
//! | `nz`      | `grid.nx`     |
//! | `dx`      | `grid.dy`     |
//! | `dz`      | `grid.dx`     |

use kwavers_core::error::KwaversError;
use kwavers_core::error::KwaversResult;
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_physics::acoustics::wave_propagation::KZKSolverTrait;
use leto::{Array2, Array3, Array4};

use super::solver::KZKSolver;
use super::{KZKConfig, PropagationDirection};
use crate::feature::SolverFeatureSet;
use crate::plugin::{PluginMetadata, PluginState};

/// Plugin adapter for the correct complex-field KZK solver.
///
/// Wraps [`KZKSolver`] behind the [`crate::plugin::Plugin`] trait so the
/// [`PhysicsCatalog`](crate::plugin::catalog::PhysicsCatalog) can instantiate it.
pub struct KzkPlugin {
    metadata: PluginMetadata,
    state: PluginState,
    solver: Option<KZKSolver>,
    config: Option<KZKConfig>,
    features: SolverFeatureSet,
    /// Cached RMS volume from full propagation, shape `(grid.ny, grid.nz, grid.nx)`.
    cached_volume: Option<Array3<f64>>,
    /// Current z-slice index into the cached volume.
    current_step: usize,
}

impl std::fmt::Debug for KzkPlugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KzkPlugin")
            .field("metadata", &self.metadata)
            .field("state", &self.state)
            .field("solver", &self.solver.as_ref().map(|_| "<solver>"))
            .field("config", &self.config)
            .field("features", &self.features)
            .field(
                "cached_volume",
                &self.cached_volume.as_ref().map(|volume| volume.shape()),
            )
            .field("current_step", &self.current_step)
            .finish()
    }
}

// SAFETY: KZKSolver owns all its data (Array3<Complex64>, FFTW plans,
// operators).  All inner types are Send + Sync — complex arrays, real
// arrays, and FFTW forward/inverse plan wrappers that are safe to share
// across threads.  KZKSolver contains no raw pointers or thread-local
// state.
unsafe impl Send for KzkPlugin {}
unsafe impl Sync for KzkPlugin {}

impl Default for KzkPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl KzkPlugin {
    /// Create new KZK plugin adapter.
    #[must_use]
    pub fn new() -> Self {
        Self {
            metadata: PluginMetadata {
                id: "kzk_solver".to_owned(),
                name: "KZK Beam Propagation Solver".to_owned(),
                version: "1.0.0".to_owned(),
                author: "Kwavers Team".to_owned(),
                description: "Complex-field KZK beam propagation using Strang splitting".to_owned(),
                license: "MIT".to_owned(),
            },
            state: PluginState::Created,
            solver: None,
            config: None,
            features: SolverFeatureSet::new(),
            cached_volume: None,
            current_step: 0,
        }
    }

    /// Create a KZK plugin with an explicit propagation direction.
    #[must_use]
    pub fn with_propagation_direction(direction: PropagationDirection) -> Self {
        let mut plugin = Self::new();
        if direction == PropagationDirection::Backward {
            plugin.features = SolverFeatureSet::TIME_REVERSAL;
        }
        plugin
    }

    /// Build a [`KZKConfig`] from grid and medium parameters.
    ///
    /// Applies the coordinate mapping: KZK axial = therapy x, KZK transverse =
    /// therapy (y, z).
    fn build_config(grid: &Grid, medium: &dyn Medium) -> KZKConfig {
        let c0 = kwavers_medium::sound_speed_at(medium, 0.0, 0.0, 0.0, grid).into_base();
        let rho0 = kwavers_medium::density_at(medium, 0.0, 0.0, 0.0, grid).into_base();
        let b_over_a = medium
            .nonlinearity_parameter(0.0, 0.0, 0.0, grid)
            .into_base();
        let alpha_power = medium.alpha_power(0.0, 0.0, 0.0, grid);
        // KZKConfig carries the k-Wave dB prefactor; convert the SI boundary
        // value back at f_ref, where the power ratio is exactly 1.
        let alpha0 = kwavers_medium::absorption::power_law::np_m_to_power_law_db_cm(
            medium.alpha_coefficient(0.0, 0.0, 0.0, grid).into_base(),
            kwavers_core::constants::MHZ_TO_HZ,
            alpha_power,
        );

        // CFL constraint: c0 * dt / dz <= 0.5 for the parabolic approximation.
        let dz = grid.dx; // therapy axial spacing → KZK axial step
        let mut dt = 0.4 * dz / c0; // conservative CFL = 0.4

        // Nyquist: dt <= 1 / (20 * f_max), where f_max ≈ 10 * fundamental.
        let frequency = 1.0e6; // 1 MHz default
        let f_max = 10.0 * frequency;
        let dt_nyquist = 1.0 / (20.0 * f_max);
        if dt > dt_nyquist {
            dt = dt_nyquist;
        }

        // Number of retarded-time samples: enough to resolve the waveform.
        let period = 1.0 / frequency;
        let mut nt = (period / dt).ceil() as usize;
        if nt < 64 {
            nt = 64; // minimum for spectral accuracy
        }

        KZKConfig {
            // Coordinate mapping: KZK nx,ny = therapy ny,nz (transverse);
            // KZK nz = therapy nx (axial).
            nx: grid.ny,
            ny: grid.nz,
            nz: grid.nx,
            dx: grid.dy,
            dz,
            propagation_direction: PropagationDirection::Forward,
            dt,
            nt,
            c0,
            rho0,
            b_over_a,
            alpha0,
            alpha_power,
            include_diffraction: true,
            diffraction_scheme: super::DiffractionScheme::Parabolic,
            sponge_fraction: None,
            include_absorption: true,
            include_nonlinearity: true,
            frequency,
            speed_map: None,
        }
    }

    /// Extract a 2D source amplitude map from the current 3D pressure field.
    ///
    /// Collapses the therapy axial (x) dimension by summing absolute values,
    /// producing a `(grid.ny, grid.nz)` amplitude map that maps to KZK
    /// transverse coordinates.
    fn extract_source(fields: &Array4<f64>, grid: &Grid) -> Array2<f64> {
        let kzk_nx = grid.ny;
        let kzk_ny = grid.nz;
        let mut source = Array2::<f64>::zeros((kzk_nx, kzk_ny));

        let pressure_field = fields
            .index_axis::<3>(0, UnifiedFieldType::Pressure.index())
            .expect("invariant: pressure field index within field stack");

        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                let mut amp = 0.0_f64;
                for ix in 0..grid.nx {
                    amp += pressure_field[[ix, iy, iz]].abs();
                }
                source[[iy, iz]] = amp;
            }
        }

        // Normalise so the peak amplitude is 1 Pa (unit source).
        let peak = source.iter().cloned().fold(0.0_f64, f64::max);
        if peak > 0.0 {
            for v in source.iter_mut() {
                *v /= peak;
            }
        }

        source
    }
}

impl crate::plugin::Plugin for KzkPlugin {
    crate::plugin_accessors!();

    fn required_fields(&self) -> Vec<UnifiedFieldType> {
        vec![UnifiedFieldType::Pressure]
    }

    fn provided_fields(&self) -> Vec<UnifiedFieldType> {
        vec![UnifiedFieldType::Pressure]
    }

    fn initialize(&mut self, grid: &Grid, medium: &dyn Medium) -> KwaversResult<()> {
        let config = Self::build_config(grid, medium);

        let solver = KZKSolver::from_feature_set(config.clone(), self.features).map_err(|msg| {
            KwaversError::InternalError(format!("KZKSolver::from_feature_set failed: {msg}"))
        })?;

        self.solver = Some(solver);
        self.config = Some(config);
        self.cached_volume = None;
        self.current_step = 0;
        self.state = PluginState::Initialized;
        Ok(())
    }

    fn update(
        &mut self,
        fields: &mut Array4<f64>,
        grid: &Grid,
        _medium: &dyn Medium,
        _dt: f64,
        _t: f64,
        _context: &mut crate::plugin::PluginContext<'_>,
    ) -> KwaversResult<()> {
        // On first call: run full z-propagation and cache the RMS volume.
        if self.cached_volume.is_none() {
            let solver = self.solver.as_mut().ok_or_else(|| {
                KwaversError::InternalError("KzkPlugin::update called before initialize".to_owned())
            })?;

            let source = Self::extract_source(fields, grid);
            solver.set_source(source, 1.0e6);

            // Collect RMS at each z-plane → volume shape (kzk_nx, kzk_ny, nz).
            let kzk_nx = solver.config.nx;
            let kzk_ny = solver.config.ny;
            let total_z = solver.config.nz;
            let mut volume = Array3::<f64>::zeros((kzk_nx, kzk_ny, total_z));

            for iz in 0..total_z {
                solver.step();
                let rms_2d = solver.current_field(); // (kzk_nx, kzk_ny)
                for i in 0..kzk_nx {
                    for j in 0..kzk_ny {
                        volume[[i, j, iz]] = rms_2d[[i, j]];
                    }
                }
            }

            self.cached_volume = Some(volume);
        }

        // Write the current z-slice back into the pressure field.
        if let Some(ref volume) = self.cached_volume {
            let total_z = volume.shape()[2];
            let step = self.current_step.min(total_z.saturating_sub(1));
            let kzk_nx = volume.shape()[0];
            let kzk_ny = volume.shape()[1];

            let mut pressure_slice = fields
                .index_axis_mut::<3>(0, UnifiedFieldType::Pressure.index())
                .expect("invariant: pressure field index within field stack");

            // Write RMS at the current axial plane (therapy x = step).
            let therapy_x = step.min(grid.nx.saturating_sub(1));
            for iy in 0..grid.ny.min(kzk_nx) {
                for iz in 0..grid.nz.min(kzk_ny) {
                    pressure_slice[[therapy_x, iy, iz]] = volume[[iy, iz, step]];
                }
            }

            if self.current_step < total_z {
                self.current_step += 1;
            }
        }

        Ok(())
    }

    fn finalize(&mut self) -> KwaversResult<()> {
        self.solver = None;
        self.config = None;
        self.cached_volume = None;
        self.current_step = 0;
        self.state = PluginState::Finalized;
        Ok(())
    }

    fn reset(&mut self) -> KwaversResult<()> {
        self.solver = None;
        self.config = None;
        self.cached_volume = None;
        self.current_step = 0;
        self.state = PluginState::Created;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
