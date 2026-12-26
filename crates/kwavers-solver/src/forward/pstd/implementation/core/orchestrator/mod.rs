//! PSTD Solver Orchestrator

use crate::fdtd::SourceHandler;
use crate::forward::pstd::implementation::k_space::PSTDKSOperators;
use crate::forward::pstd::physics::absorption::AbsorptionKernel;
use crate::forward::pstd::physics::residual_gas_absorption::ResidualGasAbsorption;
use crate::forward::pstd::propagator::axisymmetric::AsContext;
use kwavers_boundary::{Boundary, PmlExpFactors};
use kwavers_core::error::KwaversResult;
use kwavers_field::wave::WaveFields;
use kwavers_grid::Grid;
use kwavers_math::fft::{Complex64, Fft3d};
use kwavers_medium::MaterialFields;
use kwavers_receiver::recorder::simple::SensorRecorder;
use kwavers_source::{Source, SourceInjectionMode};
use leto::Array3 as LetoArray3;
use leto::{Array1, Array2, Array3, ArrayView2};
use moirai_parallel::{enumerate_mut_with, Adaptive};
use std::env;
use std::sync::Arc;

mod checkpoint;
mod construction;
mod directivity;
mod interface;
mod source;
mod staggered_density;
pub mod thermal;
#[cfg(test)]
mod thermal_tests;

pub use directivity::DirectionalSensorFilter;

fn fill_rho_sum_dense(
    dest: &mut LetoArray3<f64>,
    rhox: &LetoArray3<f64>,
    rhoy: &LetoArray3<f64>,
    rhoz: &LetoArray3<f64>,
) {
    assert_eq!(
        dest.shape(),
        rhox.shape(),
        "invariant: PSTD density-sum destination shape matches rhox shape"
    );
    assert_eq!(
        dest.shape(),
        rhoy.shape(),
        "invariant: PSTD density-sum destination shape matches rhoy shape"
    );
    assert_eq!(
        dest.shape(),
        rhoz.shape(),
        "invariant: PSTD density-sum destination shape matches rhoz shape"
    );

    if let (Some(dest_values), Some(rx_values), Some(ry_values), Some(rz_values)) = (
        dest.as_slice_mut(),
        rhox.as_slice(),
        rhoy.as_slice(),
        rhoz.as_slice(),
    ) {
        enumerate_mut_with::<Adaptive, _, _>(dest_values, |index, rho_sum| {
            *rho_sum = rx_values[index] + ry_values[index] + rz_values[index];
        });
    } else {
        let [nx, ny, nz] = dest.shape();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    dest[[i, j, k]] = rhox[[i, j, k]] + rhoy[[i, j, k]] + rhoz[[i, j, k]];
                }
            }
        }
    }
}

/// Core PSTD solver implementing the pseudospectral method
pub struct PSTDSolver {
    pub(crate) config: crate::forward::pstd::config::PSTDConfig,
    pub(crate) grid: Arc<Grid>,
    pub sensor_recorder: SensorRecorder,
    pub(crate) source_handler: SourceHandler,
    pub(crate) dynamic_sources: Vec<(Arc<dyn Source>, Array3<f64>)>,
    pub(crate) source_injection_modes: Vec<SourceInjectionMode>,
    pub(crate) temporal_sources: Vec<Option<kwavers_source::PreparedChannels>>,
    pub(crate) time_step_index: usize,
    pub(crate) fft: Arc<Fft3d>,
    /// k-space correction sinc(c_ref·|k|·dt) in r2c half-spectrum order.
    ///
    /// Shape: `(nx, ny, nz_c)` where `nz_c = nz/2 + 1` — pre-truncated at
    /// construction to save `nx·ny·(nz/2-1)·8` bytes vs. the full (nx,ny,nz)
    /// layout. All usage sites (velocity.rs, density_cartesian.rs) operate
    /// on the r2c half-spectrum, so the upper half was always unused.
    pub(crate) kappa: LetoArray3<f64>,
    /// Source k-space correction cos(c_ref·|k|·dt/2) in r2c half-spectrum order.
    ///
    /// Shape: `(nx, ny, nz_c)`, truncated at construction. Applied as a spectral
    /// filter to the additive pressure and velocity source fields, as k-Wave
    /// does. Saves `nx·ny·(nz/2-1)·8` bytes vs. the full layout.
    pub(crate) source_kappa: LetoArray3<f64>,
    pub(crate) filter: Option<LetoArray3<f64>>,
    pub(crate) c_ref: f64,
    /// Precomputed additive mass-source scale: 2·Δt / (N·c₀·Δx_min).
    pub(crate) mass_source_scale: f64,
    /// Construction-time diagnostic source time shift in samples.
    pub(crate) source_time_shift_samples: isize,
    /// Construction-time diagnostic pressure-source gain.
    pub(crate) source_gain: f64,
    pub(crate) k_max: f64,
    // dyn: boundary-strategy abstraction (ADR 012) — PML/CPML/none chosen at
    // construction; applied once per step, not per cell. Sanctioned boundary.
    pub(crate) boundary: Option<Box<dyn Boundary>>,
    /// Precomputed split-field PML factors for fused velocity and density updates.
    ///
    /// `Some` when the boundary is `CPMLBoundary`; `None` otherwise (the slow
    /// `apply_pml_to_velocity` / `apply_pml_to_density` paths remain active).
    /// Contains `exp(-σ·Δt/2)` for each grid index per axis, populated once at
    /// construction so per-step cost is O(N) multiplications (no `exp` calls).
    pub(crate) pml_exp: Option<PmlExpFactors>,
    pub fields: WaveFields,
    pub rhox: LetoArray3<f64>,
    pub rhoy: LetoArray3<f64>,
    pub rhoz: LetoArray3<f64>,
    pub(crate) p_k: LetoArray3<Complex64>,
    /// Shared velocity k-space scratch — reused for all three spatial axes sequentially.
    ///
    /// The FFT output for u_x / u_y / u_z in the density update and the filter; the
    /// inverse transforms consume their input spectrum and need no workspace. Because all axes are processed sequentially (never concurrently),
    /// a single buffer is sufficient — eliminating the former `uy_k` and `uz_k` fields
    /// (Opt-8: saves 2 × N_complex × 16 B of solver memory).
    pub(crate) ux_k: LetoArray3<Complex64>,
    /// Single k-space gradient scratch, reused for all three spatial axes sequentially.
    pub(crate) grad_k: LetoArray3<Complex64>,
    pub(crate) materials: MaterialFields,
    /// `materials.rho0` on the staggered velocity grids (#1566).
    pub(crate) staggered_density: staggered_density::StaggeredDensity<Array3<f64>>,
    /// Precomputed absorption kernel — `None` for lossless simulations.
    pub(crate) absorption: Option<AbsorptionKernel>,
    /// Raw spectral wavenumber magnitude `|k|` in r2c half-spectrum order
    /// `(nx, ny, nz_c)`, captured before the kappa cosine transform. Used to
    /// build the broadband residual-gas absorption operator's spectral shape.
    pub(crate) k_mag_half: LetoArray3<f64>,
    /// Broadband residual-gas (bubble-cloud) absorption operator — `None` until
    /// installed via `set_residual_gas_absorption`. Applies the true frequency-
    /// dependent Commander–Prosperetti attenuation spectrum each step.
    pub(crate) residual_gas_absorption: Option<ResidualGasAbsorption>,
    pub(crate) kspace_operators: Option<PSTDKSOperators>,
    pub(crate) ddx_k_shift_pos: Array1<Complex64>,
    pub(crate) ddy_k_shift_pos: Array1<Complex64>,
    pub(crate) ddz_k_shift_pos: Array1<Complex64>,
    pub(crate) ddx_k_shift_neg: Array1<Complex64>,
    pub(crate) ddy_k_shift_neg: Array1<Complex64>,
    pub(crate) ddz_k_shift_neg: Array1<Complex64>,
    /// Shared real-valued gradient IFFT scratch — reused for all three velocity axes
    /// sequentially and for the absorption L1 accumulator.
    ///
    /// **Usage pattern (per step):**
    /// 1. Velocity update: each axis writes its pressure gradient (IFFT output) into `dpx`
    ///    and the Zip immediately reads it — sequential axes never overlap (Opt-12).
    /// 2. Absorption Step 1: writes ρ₀·(div_ux + div_uy + div_uz) into `dpx`.
    /// 3. Absorption Step 3: FFT(dpx) → grad_k; scale by nabla1; IFFT → dpx (L1).
    ///    Safe: Step 1 content is consumed by the FFT before the IFFT overwrites it.
    /// 4. Absorption Step 5: reads `dpx` (L1) and `dpy` (L2) simultaneously.
    ///
    /// `dpz` was eliminated (Opt-12) because its role (velocity z-gradient scratch and
    /// absorption Step 1 accumulator) is covered by `dpx` without temporal overlap.
    pub(crate) dpx: LetoArray3<f64>,
    /// L2 scratch: holds `IFFT(|k|^(y−1)·FFT(ρ_total))` during absorption Step 4.
    ///
    /// Also used as velocity y-axis gradient IFFT buffer (fallback and fused paths).
    /// Must be a separate allocation from `dpx` because absorption Step 5 reads
    /// `dpx` (L1) and `dpy` (L2) simultaneously.
    pub(crate) dpy: LetoArray3<f64>,
    pub(crate) div_u: LetoArray3<f64>,
    /// Cached kappa-corrected velocity divergences written by `update_density_cartesian`
    /// and read by `apply_absorption_to_pressure`.  `apply_pressure_sources` zeroes `dpx`
    /// between those two calls; caching avoids 3 forward + 3 inverse FFT recomputations
    /// per step on absorbing simulations.  `div_uy` and `div_uz` are zero when the
    /// corresponding axis is singleton (ny=1 or nz=1).  Not checkpointed — recomputed
    /// from velocity fields on the first step after restore.
    pub(crate) div_ux: LetoArray3<f64>,
    pub(crate) div_uy: LetoArray3<f64>,
    pub(crate) div_uz: LetoArray3<f64>,
    /// Axisymmetric WSWA-FFT context — `Some` when `config.geometry == CylindricalAS`.
    pub(crate) as_ctx: Option<AsContext>,
    /// Per-cell acoustic absorption coefficient α(ω_c) [Np/m] at the simulation center frequency.
    ///
    /// `Some` after `populate_alpha_np_m_at_frequency()` or `set_alpha_np_m()` is called.
    /// `None` at construction and for lossless simulations (no thermal heating).
    /// `compute_acoustic_heat_source()` returns zeros when `None`.
    /// Invariant: `None` ⟺ thermal coupling has not been requested.
    /// Memory savings: N×8 bytes avoided for non-thermal simulations (2 MB at 64³, 16 MB at 128³).
    pub(crate) alpha_np_m: Option<Array3<f64>>,
    /// X-row indices at which split-field PML is bypassed during TR Dirichlet reconstruction.
    ///
    /// When `enforce_pressure_dirichlet` forces p[sensor] = data[t], the sensor cell must
    /// emit outward waves into the domain.  The split-field PML at x=0 applies
    /// exp(-sigma_max * dt/2) to velocity and density twice per step, suppressing the
    /// driven amplitude by exp(-sigma_max * dt) ≈ 0.66 per step and collapsing the
    /// reconstruction amplitude to ~0 after many steps.  Setting this list to the sensor
    /// x-indices causes apply_pml_to_velocity and apply_pml_to_density to skip PML at
    /// those rows (save before, restore after), matching KWave.jl's CPML bypass at TR
    /// source cells and allowing the Dirichlet pressure to drive waves normally.
    pub(crate) dirichlet_pml_bypass_x: Vec<usize>,
    /// Reusable yz-plane scratch for preserving Dirichlet-PML bypass rows.
    ///
    /// Shape is `((dirichlet_pml_bypass_x.len()), ny, nz)`. Velocity and density
    /// components reuse the same buffer sequentially, eliminating per-step
    /// `Array2` allocations in the bypass path.
    pub(crate) pml_bypass_plane_scratch: Array3<f64>,
    /// Optional 2D k-space directional sensor filter (`None` when directivity
    /// is unset or all sensors are omnidirectional — zero runtime overhead).
    pub(crate) directional_filter: Option<DirectionalSensorFilter>,
}

impl PSTDSolver {
    /// Reset all dynamic wavefield, PML, sensor, k-space scratch, and step state
    /// to zero while preserving precomputed FFT plans, `kappa`, `materials`, grid
    /// geometry, installed sources (`source_handler`, `dynamic_sources`,
    /// `temporal_sources`), `dirichlet_pml_bypass_x`, `residual_gas_absorption`,
    /// `alpha_np_m`, and `as_ctx` scratch buffers.
    ///
    /// Note: this leaves the solver in the zero state and does **not** re-apply
    /// construction-time initial conditions (`source.p0` / `source.u0`) or re-seed
    /// split densities and half-step velocities. Calling `run_orchestrated()` on an
    /// IVP solver immediately after `reset_fields()` will record the zeroed
    /// `fields.p` unless initial conditions are re-seeded first.
    pub fn reset_fields(&mut self) {
        self.time_step_index = 0;
        self.fields.p.fill(0.0);
        self.fields.ux.fill(0.0);
        self.fields.uy.fill(0.0);
        self.fields.uz.fill(0.0);
        self.rhox.fill(0.0);
        self.rhoy.fill(0.0);
        self.rhoz.fill(0.0);
        let zero_c = Complex64::new(0.0, 0.0);
        self.p_k.fill(zero_c);
        self.ux_k.fill(zero_c);
        self.grad_k.fill(zero_c);
        self.dpx.fill(0.0);
        self.dpy.fill(0.0);
        self.div_u.fill(0.0);
        self.div_ux.fill(0.0);
        self.div_uy.fill(0.0);
        self.div_uz.fill(0.0);
        self.pml_bypass_plane_scratch.fill(0.0);
        if let Some(boundary) = self.boundary.as_mut() {
            boundary.reset();
        }
        if let Some(operators) = self.kspace_operators.as_mut() {
            operators.reset_leapfrog();
        }
        self.sensor_recorder.reset();
    }

    /// Compute total density (rhox + rhoy + rhoz) into the provided buffer
    pub fn fill_rho_sum(&self, dest: &mut LetoArray3<f64>) {
        fill_rho_sum_dense(dest, &self.rhox, &self.rhoy, &self.rhoz);
    }

    #[must_use]
    pub fn sensor_indices(&self) -> &[(usize, usize, usize)] {
        self.sensor_recorder.sensor_indices()
    }

    #[must_use]
    pub fn extract_pressure_data(&self) -> Option<Array2<f64>> {
        self.sensor_recorder.extract_pressure_data()
    }

    /// Borrow the full allocated sensor pressure buffer without cloning.
    #[must_use]
    pub fn pressure_data_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.sensor_recorder.pressure_data_view()
    }

    /// Borrow only recorded sensor pressure samples without cloning.
    #[must_use]
    pub fn recorded_pressure_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.sensor_recorder.recorded_pressure_view()
    }

    #[must_use]
    pub fn get_timestep(&self) -> f64 {
        self.config.dt
    }

    /// Register x-row indices at which the split-field PML is bypassed.
    ///
    /// Use during TR Dirichlet reconstruction: sensor cells at the PML boundary
    /// must emit waves into the domain; bypassing PML at those rows allows the
    /// forced pressure to drive velocity and density without split-field damping.
    pub fn set_dirichlet_pml_bypass_x(&mut self, rows: Vec<usize>) {
        self.dirichlet_pml_bypass_x = rows;
        self.resize_pml_bypass_scratch();
    }

    /// Configure per-sensor 2D k-space directional filtering (`kSensorDirectivity`).
    ///
    /// Sensors sharing the same `(angle, pattern, size)` profile are grouped so
    /// each unique profile requires only one 2D inverse FFT per step. If all
    /// sensors are omnidirectional, the filter is cleared (`None`) so the
    /// zero-overhead unfiltered recording path remains active.
    ///
    /// # Errors
    /// - Returns [`kwavers_core::error::KwaversError::FeatureNotAvailable`] if
    ///   `grid.nz != 1` or the solver uses axisymmetric cylindrical geometry.
    /// - Returns [`kwavers_core::error::KwaversError::InvalidInput`] if called
    ///   after recording starts, or if
    ///   `directivities.len() != self.sensor_recorder.sensor_indices().len()`.
    pub fn set_sensor_directivity(
        &mut self,
        directivities: &[kwavers_receiver::SensorDirectivity],
    ) -> KwaversResult<()> {
        if self.config.geometry == crate::geometry::SolverGeometry::CylindricalAS {
            return Err(kwavers_core::error::KwaversError::FeatureNotAvailable(
                "2D k-space sensor directivity is not supported for axisymmetric cylindrical PSTD geometry"
                    .to_owned(),
            ));
        }
        if self.time_step_index != 0 || self.sensor_recorder.recorded_sample_count() != 0 {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "Cannot configure sensor directivity after recording starts".to_owned(),
            ));
        }
        let shape = (self.grid.nx, self.grid.ny, self.grid.nz);
        let spacing = (self.grid.dx, self.grid.dy);
        let indices = self.sensor_recorder.sensor_indices();
        self.directional_filter =
            DirectionalSensorFilter::try_new(shape, spacing, indices, directivities)?;
        Ok(())
    }

    /// Clear any configured directional sensor filter and revert to
    /// omnidirectional recording.
    pub fn clear_sensor_directivity(&mut self) {
        self.directional_filter = None;
    }

    /// Record the current pressure field, applying 2D k-space directional
    /// filtering only when configured and the recorder will store pressure
    /// values on this step.
    #[inline]
    pub(crate) fn record_pressure_step(&mut self) -> KwaversResult<()> {
        if let Some(ref mut filter) = self.directional_filter {
            if self.sensor_recorder.will_record_pressure() {
                let values = filter.apply(&self.fields.p);
                return self
                    .sensor_recorder
                    .record_step_values(&self.fields.p, values);
            }
        }
        self.sensor_recorder.record_step(&self.fields.p)
    }

    /// Pressure field.
    #[must_use]
    pub fn pressure_field(&self) -> &leto::Array3<f64> {
        &self.fields.p
    }
    /// Particle velocity fields, available only for the coupled first-order method.
    ///
    /// # Panics
    /// Panics for KSpaceSecondOrder, which does not evolve particle velocity.
    #[must_use]
    pub fn velocity_fields(&self) -> (&leto::Array3<f64>, &leto::Array3<f64>, &leto::Array3<f64>) {
        assert!(
            self.config.kspace_method
                == crate::forward::pstd::config::KSpaceMethod::KSpaceFirstOrder,
            "KSpaceSecondOrder does not evolve particle velocity"
        );
        (&self.fields.ux, &self.fields.uy, &self.fields.uz)
    }
    /// Record the constructed IVP state once, including u at -dt/2.
    /// No propagation or alteration of the initialized fields occurs here.
    pub(super) fn record_initial_ivp(&mut self) -> KwaversResult<()> {
        if self.time_step_index == 0
            && self.source_handler.has_initial_pressure()
            && self.sensor_recorder.recorded_sample_count() == 0
        {
            self.record_pressure_step()?;
            if self.sensor_recorder.needs_velocity() {
                self.sensor_recorder.record_velocity_step(
                    &self.fields.ux,
                    &self.fields.uy,
                    &self.fields.uz,
                )?;
            }
        }
        Ok(())
    }

    /// Run orchestrated.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn run_orchestrated(&mut self, steps: usize) -> KwaversResult<Option<Array2<f64>>> {
        // Record the initial state only for IVP (p0) sources, matching k-Wave's convention:
        // k-Wave's step t=0 overrides the computed pressure with p0 before recording, so
        // sensor column 0 = p0.  For time-varying sources k-Wave records p(dt) at column 0
        // (state after the first update), so we must NOT emit the zero initial state here —
        // doing so would shift every time-varying source output by +1 step vs k-Wave.
        if steps > 0 {
            self.record_initial_ivp()?;
        }
        for _ in 0..steps {
            self.step_forward()?;
        }
        Ok(self.sensor_recorder.extract_pressure_data())
    }
}

/// Pstd source time shift samples.
pub(super) fn pstd_source_time_shift_samples() -> isize {
    match env::var("KWAVERS_PSTD_SOURCE_TIME_SHIFT") {
        Ok(value) => value.trim().parse::<isize>().unwrap_or(0),
        Err(_) => 0,
    }
}

/// Pstd source gain.
pub(super) fn pstd_source_gain() -> f64 {
    match env::var("KWAVERS_PSTD_SOURCE_GAIN") {
        Ok(value) => value.trim().parse::<f64>().unwrap_or(1.0),
        Err(_) => 1.0,
    }
}

impl std::fmt::Debug for PSTDSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PSTDSolver")
            .field("config", &self.config)
            .field("grid", &self.grid)
            .field("sensor_recorder", &self.sensor_recorder)
            .field("source_handler", &self.source_handler)
            .field("dynamic_sources", &self.dynamic_sources.len())
            .field("source_injection_modes", &self.source_injection_modes)
            .field("temporal_sources", &self.temporal_sources.len())
            .field("time_step_index", &self.time_step_index)
            .field("fft", &"<fft-plan>")
            .field("kappa", &self.kappa.shape())
            .field("source_kappa", &self.source_kappa.shape())
            .field("filter", &self.filter.as_ref().map(|v| v.shape()))
            .field("c_ref", &self.c_ref)
            .field("mass_source_scale", &self.mass_source_scale)
            .field("source_time_shift_samples", &self.source_time_shift_samples)
            .field("source_gain", &self.source_gain)
            .field("k_max", &self.k_max)
            .field("boundary", &"<boundary>")
            .field("pml_exp", &self.pml_exp.is_some())
            .field("fields", &self.fields)
            .field("rhox", &self.rhox.shape())
            .field("rhoy", &self.rhoy.shape())
            .field("rhoz", &self.rhoz.shape())
            .field("p_k", &self.p_k.shape())
            .field("ux_k", &self.ux_k.shape())
            .field("grad_k", &self.grad_k.shape())
            .field("materials", &self.materials)
            .field("staggered_density", &self.staggered_density)
            .field("absorption", &self.absorption.is_some())
            .field("k_mag_half", &self.k_mag_half.shape())
            .field(
                "residual_gas_absorption",
                &self.residual_gas_absorption.is_some(),
            )
            .field("kspace_operators", &self.kspace_operators.is_some())
            .field("ddx_k_shift_pos", &self.ddx_k_shift_pos.len())
            .field("ddy_k_shift_pos", &self.ddy_k_shift_pos.len())
            .field("ddz_k_shift_pos", &self.ddz_k_shift_pos.len())
            .field("ddx_k_shift_neg", &self.ddx_k_shift_neg.len())
            .field("ddy_k_shift_neg", &self.ddy_k_shift_neg.len())
            .field("ddz_k_shift_neg", &self.ddz_k_shift_neg.len())
            .field("dpx", &self.dpx.shape())
            .field("dpy", &self.dpy.shape())
            .field("div_u", &self.div_u.shape())
            .field("div_ux", &self.div_ux.shape())
            .field("div_uy", &self.div_uy.shape())
            .field("div_uz", &self.div_uz.shape())
            .field("as_ctx", &self.as_ctx.is_some())
            .field("alpha_np_m", &self.alpha_np_m.as_ref().map(|v| v.shape()))
            .field("dirichlet_pml_bypass_x", &self.dirichlet_pml_bypass_x)
            .field(
                "pml_bypass_plane_scratch",
                &self.pml_bypass_plane_scratch.shape(),
            )
            .field("directional_filter", &self.directional_filter.is_some())
            .finish()
    }
}
