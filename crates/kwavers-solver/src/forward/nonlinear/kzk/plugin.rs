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
//! | `dx`      | `grid.dy` (= `grid.dz`) |
//! | `dz`      | `grid.dx`     |
//!
//! [`KZKConfig`] has one transverse spacing, so the adapter requires
//! `grid.dy == grid.dz` and rejects anisotropic transverse grids instead of
//! silently using `grid.dy` for both axes.
//!
//! # Units
//!
//! The source plane is taken in pascals and marched at its physical
//! amplitude, so the nonlinear term `β p ∂p/∂τ / (ρ₀c₀³)` sees the real
//! pressure and the plane-wave shock distance `ρ₀c₀³/(βωp₀)` is the
//! physical one (Hamilton & Blackstock 1998 §4.3, eq. 4.3.5). The volume
//! written back holds the RMS pressure over one period in pascals.
//!
//! # Source plane
//!
//! The source is the therapy axial plane `x = x_s` with the largest peak
//! |p|. KZK plane `k` lies at `z = k·dz` downstream of it, so it is written
//! back to therapy plane `x = x_s + k`; planes upstream of `x_s` are left
//! untouched and the march stops at the last therapy plane.

use aequitas::systems::si::quantities::Frequency;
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
    /// Therapy axial index of the source plane (KZK plane 0).
    source_x: usize,
    /// Source fundamental; `None` uses the medium's reference frequency.
    source_frequency: Option<Frequency<f64>>,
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
            .field("source_x", &self.source_x)
            .field("source_frequency", &self.source_frequency)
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
            source_x: 0,
            source_frequency: None,
        }
    }

    /// Set the source fundamental frequency marched by the solver.
    ///
    /// Without it the adapter uses [`Medium::reference_frequency`]. The
    /// frequency sets the retarded-time window (one period), the Nyquist
    /// bound on `dt` and the carrier of the source plane.
    #[must_use]
    pub fn with_source_frequency(mut self, frequency: Frequency<f64>) -> Self {
        self.source_frequency = Some(frequency);
        self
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
    ///
    /// # Errors
    ///
    /// Returns [`KwaversError::InvalidInput`] when `grid.dy != grid.dz` (the
    /// KZK operators use one transverse spacing) or the source frequency is
    /// not finite and positive.
    fn build_config(
        grid: &Grid,
        medium: &dyn Medium,
        source_frequency: Option<Frequency<f64>>,
    ) -> KwaversResult<KZKConfig> {
        if (grid.dy - grid.dz).abs() > 1e-12 * grid.dy.max(grid.dz) {
            return Err(KwaversError::InvalidInput(format!(
                "KZK plugin needs equal transverse spacings, got dy = {} m and dz = {} m",
                grid.dy, grid.dz
            )));
        }
        let frequency = source_frequency
            .unwrap_or_else(|| medium.reference_frequency())
            .into_base();
        if !frequency.is_finite() || frequency <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "KZK source frequency must be finite and positive, got {frequency} Hz"
            )));
        }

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
        // The therapy axial spacing is the KZK axial step.
        let dz = grid.dx;
        // Nyquist: dt <= 1 / (20 * f_max), where f_max ≈ 10 * fundamental.
        let dt_bound = (0.4 * dz / c0).min(1.0 / (200.0 * frequency));

        // The retarded-time window spans exactly one source period, so the
        // periodic spectral derivative and absorption masks see a whole
        // number of cycles (the fundamental is DFT bin 1).
        let period = 1.0 / frequency;
        let nt = ((period / dt_bound).ceil() as usize).max(64);
        let dt = period / nt as f64;

        Ok(KZKConfig {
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
            ..KZKConfig::default()
        })
    }

    /// Extract the source plane (Pa) and its therapy axial index from the
    /// current 3D pressure field.
    ///
    /// The source plane is the therapy axial plane `x = ix` with the largest
    /// peak |p| (the first such plane on a tie); its signed values become the
    /// KZK source amplitude map `A(y, z)` in pascals, so a negative value is a
    /// π phase. Nothing is normalised: the march runs at the physical
    /// amplitude (#1431).
    fn extract_source(fields: &Array4<f64>, grid: &Grid) -> KwaversResult<(Array2<f64>, usize)> {
        let pressure_field = fields
            .index_axis::<3>(0, UnifiedFieldType::Pressure.index())
            .map_err(|err| {
                KwaversError::InvalidInput(format!("KZK plugin: no pressure field: {err}"))
            })?;

        let mut source_x = 0;
        let mut source_peak = 0.0_f64;
        for ix in 0..grid.nx {
            let mut plane_peak = 0.0_f64;
            for iy in 0..grid.ny {
                for iz in 0..grid.nz {
                    plane_peak = plane_peak.max(pressure_field[[ix, iy, iz]].abs());
                }
            }
            if plane_peak > source_peak {
                source_peak = plane_peak;
                source_x = ix;
            }
        }

        let mut source = Array2::<f64>::zeros((grid.ny, grid.nz));
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                source[[iy, iz]] = pressure_field[[source_x, iy, iz]];
            }
        }
        Ok((source, source_x))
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
        let config = Self::build_config(grid, medium, self.source_frequency)?;

        let solver = KZKSolver::from_feature_set(config.clone(), self.features).map_err(|msg| {
            KwaversError::InternalError(format!("KZKSolver::from_feature_set failed: {msg}"))
        })?;

        self.solver = Some(solver);
        self.config = Some(config);
        self.cached_volume = None;
        self.current_step = 0;
        self.source_x = 0;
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

            let (source, source_x) = Self::extract_source(fields, grid)?;
            let frequency = solver.config.frequency;
            solver.set_source(source, frequency);
            self.source_x = source_x;

            // Collect RMS at each z-plane → volume shape (kzk_nx, kzk_ny, nz).
            // Plane iz is at z = iz·dz downstream of the source plane, so it
            // maps to therapy x = source_x + iz; march only the planes that
            // fall inside the grid.
            let kzk_nx = solver.config.nx;
            let kzk_ny = solver.config.ny;
            let total_z = solver.config.nz.saturating_sub(source_x);
            let mut volume = Array3::<f64>::zeros((kzk_nx, kzk_ny, total_z));

            for iz in 0..total_z {
                if iz > 0 {
                    solver.step();
                }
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
                .map_err(|err| {
                    KwaversError::InvalidInput(format!("KZK plugin: no pressure field: {err}"))
                })?;

            // Write RMS at the current axial plane, `step` planes downstream
            // of the source plane (total_z = nx − source_x keeps it in the grid).
            let therapy_x = (self.source_x + step).min(grid.nx.saturating_sub(1));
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
        self.source_x = 0;
        self.state = PluginState::Finalized;
        Ok(())
    }

    fn reset(&mut self) -> KwaversResult<()> {
        self.solver = None;
        self.config = None;
        self.cached_volume = None;
        self.current_step = 0;
        self.source_x = 0;
        self.state = PluginState::Created;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
