//! Public solver accessors: GPU accelerator hookup, CPML enable, CFL helpers,
//! sensor data extraction, orchestrated run loop.

use leto::{Array3, ArrayView2};
use log::info;
use std::sync::Arc;

use super::{FdtdGpuAccelerator, GenericFdtdSolver};
use crate::forward::fdtd::config::{FdtdConfig, KSpaceCorrectionMode, TemporalScheme};
use kwavers_boundary::cpml::{CPMLBoundary, CPMLConfig};
use kwavers_core::error::{KwaversError, KwaversResult};

impl GenericFdtdSolver<Array3<f64>> {
    pub fn set_gpu_accelerator(&mut self, accelerator: Arc<dyn FdtdGpuAccelerator>) {
        self.gpu_accelerator = Some(accelerator);
    }

    /// Enable C-PML boundary conditions.
    ///
    /// # Errors
    ///
    /// Returns [`crate::KwaversError::InvalidInput`] when `kspace_correction =
    /// Spectral` is active. C-PML's convolutional memory update requires
    /// finite-difference gradients; spectral mode computes gradients entirely
    /// in k-space and never calls the CPML update, so enabling CPML with
    /// spectral mode is a silent no-op that hides a configuration mistake.
    ///
    /// Yoshida4 also rejects C-PML: its fixed forward-time history cannot
    /// be used inside signed composition stages.
    ///
    /// **Resolution**: either set `kspace_correction = KSpaceCorrectionMode::None`
    /// (classical FD + CPML), or use a non-CPML absorbing layer (e.g. the
    /// kwavers multiplicative PML).
    ///
    /// **Reference**: Roden & Gedney (2000), *Microwave Opt. Technol. Lett.*
    /// 27(5), 334–339 — CPML assumes explicit FD curl operators.
    pub fn enable_cpml(
        &mut self,
        config: CPMLConfig,
        dt: f64,
        max_sound_speed: f64,
    ) -> KwaversResult<()> {
        // Invariant: Spectral k-space correction and CPML are mutually exclusive.
        // CPML's convolutional memory update modifies finite-difference gradient
        // arrays (dvx_scratch, dvy_scratch, etc.) that are absent in the spectral
        // path — the spectral update computes gradients via FFT and skips the CPML
        // correction branch entirely.  Permitting this combination would leave the
        // user with absorbing boundaries that do nothing while Spectral mode is on.
        if self.config.kspace_correction == KSpaceCorrectionMode::Spectral {
            return Err(KwaversError::InvalidInput(
                "KSpaceCorrectionMode::Spectral is incompatible with C-PML absorbing \
                 boundaries. CPML requires finite-difference gradient arrays that are \
                 not produced by the spectral path. Either set \
                 `kspace_correction = KSpaceCorrectionMode::None` or use a \
                 non-CPML absorbing layer."
                    .to_owned(),
            ));
        }
        if self.config.temporal_scheme == TemporalScheme::Yoshida4 {
            return Err(FdtdConfig::yoshida_incompatible("C-PML memory"));
        }
        info!("Enabling C-PML boundary conditions");
        self.cpml_boundary = Some(CPMLBoundary::new_with_time_step(
            config,
            &self.grid,
            max_sound_speed,
            Some(dt),
        )?);
        Ok(())
    }

    /// Reference sound speed `c_ref`: on the k-space path the speed the κ
    /// operators are built with, from `FdtdConfig::reference_sound_speed`
    /// (default `max(c0)`, as in PSTD; #1865); on the stencil path, which
    /// builds no κ, the sampled maximum [`Self::max_sound_speed`].
    #[must_use]
    pub fn reference_sound_speed(&self) -> f64 {
        self.kspace_ops
            .as_ref()
            .map_or_else(|| self.max_sound_speed(), |ops| ops.reference_speed())
    }

    /// Maximum `c_max` of the sampled sound speed: the speed the stability
    /// gate checked at construction. It equals [`Self::reference_sound_speed`]
    /// under the default policy.
    #[must_use]
    pub fn max_sound_speed(&self) -> f64 {
        self.time_contract.sampled_max_speed()
    }

    /// Stable step estimate with the configured safety margin, spatial
    /// operator (stencil or κ-corrected k-space), effective dimension and
    /// temporal scheme fixed at construction.
    ///
    /// On the k-space path the bound is k-Wave's
    /// `2/(c_ref·k_max)·asin(c_ref/c)`, which is `f64::INFINITY` for
    /// `max_sound_speed ≤ c_ref`: the κ-corrected leapfrog is stable at any
    /// step there, which includes the sampled medium itself
    /// ([`Self::reference_sound_speed`]).
    pub fn max_stable_dt(&self, max_sound_speed: f64) -> f64 {
        self.time_contract.limit(max_sound_speed) * self.config.cfl_factor
    }

    /// Check a positive finite timestep against the safety-scaled CFL bound.
    pub fn check_cfl_stability(&self, dt: f64, max_sound_speed: f64) -> bool {
        dt.is_finite() && dt > 0.0 && dt <= self.max_stable_dt(max_sound_speed)
    }

    pub(in crate::forward::fdtd) fn validate_plugin_timestep(&self, dt: f64) -> KwaversResult<()> {
        self.time_contract.validate(&self.config, dt)?;
        let max_dt = self.max_stable_dt(self.time_contract.sampled_max_speed());
        if dt > max_dt {
            return Err(KwaversError::Physics(
                kwavers_core::error::PhysicsError::NumericalInstability {
                    timestep: dt,
                    cfl_limit: max_dt,
                },
            ));
        }
        Ok(())
    }

    /// Extract recorded sensor data as `Array2<f64>`
    /// Returns None if no sensors are configured or no data has been recorded
    pub fn extract_recorded_sensor_data(&self) -> Option<leto::Array2<f64>> {
        self.sensor_recorder.extract_pressure_data()
    }

    /// Borrow the full allocated recorded sensor buffer without cloning.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    #[must_use]
    pub fn recorded_sensor_data_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.sensor_recorder.pressure_data_view()
    }

    /// Borrow only populated recorded sensor samples without cloning.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    #[must_use]
    pub fn recorded_sensor_prefix_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.sensor_recorder.recorded_pressure_view()
    }
    /// Advance the solver and return the populated pressure history.
    ///
    /// As in PSTD, initial-pressure runs record p0 before the first update.
    /// For driven runs, column zero is the first post-step field.
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    pub fn run_orchestrated(&mut self, steps: usize) -> KwaversResult<Option<leto::Array2<f64>>> {
        if steps > 0 && self.time_step_index == 0 && self.source_handler.has_initial_pressure() {
            self.validate_next_step()?;
            self.sensor_recorder.record_step(&self.fields.p)?;
        }
        for _ in 0..steps {
            self.step_forward()?;
        }
        Ok(self
            .recorded_sensor_prefix_view()
            .map(|recorded| recorded.to_contiguous()))
    }
}

#[cfg(test)]
mod tests {
    use crate::forward::fdtd::config::{FdtdConfig, KSpaceCorrectionMode};
    use crate::forward::fdtd::FdtdSolver;
    use kwavers_boundary::cpml::CPMLConfig;
    use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
    use kwavers_core::error::KwaversError;
    use kwavers_grid::Grid;
    use kwavers_medium::HomogeneousMedium;
    use kwavers_source::GridSource;

    const DRIVE: [f64; 4] = [2.0, -3.0, 4.0, 7.0];

    fn recording_solver(initial_pressure: Option<f64>) -> FdtdSolver {
        use kwavers_source::SourceMode;
        use leto::{Array2, Array3};

        let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
        let point = [4, 4, 4];
        let mut sensor_mask = Array3::from_elem([8, 8, 8], false);
        sensor_mask[point] = true;
        let mut p_mask = Array3::zeros([8, 8, 8]);
        p_mask[point] = 1.0;
        let source = GridSource {
            p0: initial_pressure.map(|p| {
                let mut field = Array3::zeros([8, 8, 8]);
                field[point] = p;
                field
            }),
            p_mask: Some(p_mask),
            p_signal: Some(Array2::from_shape_vec([1, DRIVE.len()], DRIVE.to_vec()).unwrap()),
            p_mode: SourceMode::Dirichlet,
            ..GridSource::new_empty()
        };
        let config = FdtdConfig {
            dt: 1e-7,
            nt: DRIVE.len(),
            sensor_mask: Some(sensor_mask),
            ..FdtdConfig::default()
        };
        FdtdSolver::new(config, &grid, &medium, source).unwrap()
    }

    #[test]
    fn fdtd_sample_prefix_contains_first_and_last_driven_steps() {
        let mut solver = recording_solver(None);
        let first = solver.run_orchestrated(2).unwrap().unwrap();
        assert_eq!(first.shape(), [1, 2]);
        assert_eq!(first.as_slice().unwrap(), &DRIVE[..2]);

        let completed = solver.run_orchestrated(2).unwrap().unwrap();
        assert_eq!(completed.shape(), [1, DRIVE.len()]);
        assert_eq!(completed.as_slice().unwrap(), &DRIVE);
    }

    #[test]
    fn fdtd_sample_prefix_includes_initial_pressure_only_once() {
        let mut solver = recording_solver(Some(13.0));
        let empty = solver.run_orchestrated(0).unwrap().unwrap();
        assert_eq!(empty.shape(), [1, 0]);
        let first = solver.run_orchestrated(2).unwrap().unwrap();
        assert_eq!(first.as_slice().unwrap(), &[13.0, 2.0, -3.0]);

        let completed = solver.run_orchestrated(2).unwrap().unwrap();
        assert_eq!(completed.as_slice().unwrap(), &[13.0, 2.0, -3.0, 4.0, 7.0]);
    }

    #[test]
    fn fdtd_rejected_yoshida_run_does_not_record_initial_pressure() {
        use crate::forward::fdtd::config::TemporalScheme;

        let with_cpml = || {
            let mut solver = recording_solver(Some(13.0));
            solver
                .enable_cpml(CPMLConfig::with_thickness(2), 1e-7, 1500.0)
                .unwrap();
            solver
        };

        let mut retry = with_cpml();
        retry.config.temporal_scheme = TemporalScheme::Yoshida4;
        let error = retry.run_orchestrated(DRIVE.len()).unwrap_err();
        assert!(error.to_string().contains("C-PML memory"));
        assert_eq!(retry.run_orchestrated(0).unwrap().unwrap().shape(), [1, 0]);

        retry.config.temporal_scheme = TemporalScheme::Leapfrog;
        let mut direct = with_cpml();
        let fresh = direct.run_orchestrated(DRIVE.len()).unwrap().unwrap();
        let replay = retry.run_orchestrated(DRIVE.len()).unwrap().unwrap();
        assert_eq!(replay.as_slice().unwrap(), fresh.as_slice().unwrap());
        assert_eq!(replay.as_slice().unwrap(), &[13.0, 2.0, -3.0, 4.0, 7.0]);
    }

    /// Construct a minimal FdtdSolver for accessor tests.
    ///
    /// Uses a 16³ grid with dx=dy=dz=1 mm, homogeneous water-like medium,
    /// no source, and a 4-cell CPML (fits inside the 16-cell grid).
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    fn build_solver(kspace_correction: KSpaceCorrectionMode) -> FdtdSolver {
        let grid = Grid::new(16, 16, 16, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.0,
            0.0,
            &grid,
        );
        let source = GridSource::new_empty();
        let config = FdtdConfig {
            kspace_correction,
            dt: 1e-7,
            nt: 10,
            ..FdtdConfig::default()
        };
        FdtdSolver::new(config, &grid, &medium, source).unwrap()
    }

    /// ## Theorem
    /// `enable_cpml` returns `KwaversError::InvalidInput` when
    /// `kspace_correction = KSpaceCorrectionMode::Spectral`.
    ///
    /// ## Proof
    /// CPML's convolutional update modifies finite-difference gradient arrays
    /// (dvx_scratch, etc.) that the spectral path does not produce.
    /// Permitting the combination silently bypasses the CPML corrections.
    /// The guard at the top of `enable_cpml` detects this state and returns
    /// `InvalidInput` before any boundary allocation occurs.
    /// # Panics
    /// - Panics with `"expected KwaversError::InvalidInput for Spectral+CPML, got {:?}"`.
    ///
    #[test]
    fn enable_cpml_rejects_spectral_kspace_correction() {
        let mut solver = build_solver(KSpaceCorrectionMode::Spectral);
        let cpml_config = CPMLConfig::with_thickness(4);
        let result = solver.enable_cpml(cpml_config, 1e-7, SOUND_SPEED_WATER_SIM);

        let err =
            result.expect_err("enable_cpml must return Err when kspace_correction = Spectral");
        let KwaversError::InvalidInput(ref msg) = err else {
            panic!(
                "expected KwaversError::InvalidInput for Spectral+CPML, got {:?}",
                err
            );
        };
        assert!(
            msg.contains("Spectral"),
            "error message must reference 'Spectral'; got: {msg}"
        );
        assert!(
            msg.contains("incompatible") || msg.contains("C-PML") || msg.contains("CPML"),
            "error message must reference the incompatibility; got: {msg}"
        );
    }

    /// ## Theorem
    /// `enable_cpml` returns `Ok(())` when
    /// `kspace_correction = KSpaceCorrectionMode::None`.
    ///
    /// ## Proof
    /// `None` mode uses finite-difference stencils; CPML gradient corrections
    /// are applied at each step.  The guard passes and `CPMLBoundary` is
    /// constructed from the supplied config, grid, and time step.
    /// # Panics
    /// - Panics if `enable_cpml must succeed when kspace_correction = None`.
    ///
    #[test]
    fn enable_cpml_accepts_none_kspace_correction() {
        let mut solver = build_solver(KSpaceCorrectionMode::None);
        let cpml_config = CPMLConfig::with_thickness(4);
        solver
            .enable_cpml(cpml_config, 1e-7, SOUND_SPEED_WATER_SIM)
            .expect("enable_cpml must succeed when kspace_correction = None");
        // Verify the boundary is now installed and carries the requested
        // thickness (value check, not just presence).
        let cpml = solver
            .cpml_boundary
            .as_ref()
            .expect("cpml_boundary must be Some after successful enable_cpml");
        assert_eq!(
            cpml.thickness(),
            4,
            "installed CPML must carry the requested thickness"
        );
    }
}
