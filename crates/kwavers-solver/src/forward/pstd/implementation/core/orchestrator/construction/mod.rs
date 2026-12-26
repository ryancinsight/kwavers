mod ivp_velocity;
mod second_order_contract;
mod stability;

use super::{pstd_source_gain, pstd_source_time_shift_samples, PSTDSolver};
use crate::fdtd::SourceHandler;
use crate::forward::pstd::config::{BoundaryConfig, CompatibilityMode, KSpaceMethod, PSTDConfig};
use crate::forward::pstd::implementation::k_space::{PSTDKSGrid, PSTDKSOperators};
use crate::forward::pstd::numerics::operators::build_spectral_operators;
use crate::forward::pstd::numerics::spectral_correction::SpectralCorrectionMethod;
use crate::forward::pstd::physics::absorption::initialize_absorption_operators;
use crate::forward::pstd::propagator::axisymmetric::AsContext;
use crate::forward::pstd::utils::compute_k_magnitude;
use crate::geometry::SolverGeometry;
use kwavers_boundary::{CPMLBoundary, DomainPMLBoundary};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_field::wave::WaveFields;
use kwavers_grid::Grid;
use kwavers_math::fft::shift_operators::generate_shift_1d;
use kwavers_medium::MaterialFields;
use kwavers_medium::Medium;
use kwavers_receiver::recorder::simple::SensorRecorder;
use kwavers_source::GridSource;
use leto::Array3;
use moirai_parallel::{enumerate_mut_with, for_each_chunk_triple_mut_enumerated_with, Adaptive};
use std::sync::Arc;

const DENSE_CONSTRUCTION_CHUNK: usize = 4096;

fn apply_kappa_cosine_transform(k_mag: &mut Array3<f64>, scale: f64) {
    if let Some(values) = k_mag.as_slice_mut() {
        enumerate_mut_with::<Adaptive, _, _>(values, |_index, value| {
            *value = (scale * *value).cos();
        });
    } else {
        let [nx, ny, nz] = k_mag.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    k_mag[[i, j, k]] = (scale * k_mag[[i, j, k]]).cos();
                }
            }
        }
    }
}

fn split_initial_density_components(
    rhox: &mut Array3<f64>,
    rhoy: &mut Array3<f64>,
    rhoz: &mut Array3<f64>,
    total_density: &Array3<f64>,
    divisor: f64,
    has_y_dim: bool,
    has_z_dim: bool,
) {
    assert_eq!(
        rhox.shape(),
        rhoy.shape(),
        "invariant: PSTD split-density rhox and rhoy shapes match"
    );
    assert_eq!(
        rhox.shape(),
        rhoz.shape(),
        "invariant: PSTD split-density rhox and rhoz shapes match"
    );
    assert_eq!(
        rhox.shape(),
        total_density.shape(),
        "invariant: PSTD split-density destination shape matches total density shape"
    );

    if let (Some(rx_values), Some(ry_values), Some(rz_values), Some(rho_values)) = (
        rhox.as_slice_mut(),
        rhoy.as_slice_mut(),
        rhoz.as_slice_mut(),
        total_density.as_slice(),
    ) {
        for_each_chunk_triple_mut_enumerated_with::<Adaptive, _, _, _, _>(
            rx_values,
            ry_values,
            rz_values,
            DENSE_CONSTRUCTION_CHUNK,
            |chunk_index, rx_chunk, ry_chunk, rz_chunk| {
                let start = chunk_index * DENSE_CONSTRUCTION_CHUNK;
                for (offset, rx) in rx_chunk.iter_mut().enumerate() {
                    let share = rho_values[start + offset] / divisor;
                    *rx = share;
                    ry_chunk[offset] = if has_y_dim { share } else { 0.0 };
                    rz_chunk[offset] = if has_z_dim { share } else { 0.0 };
                }
            },
        );
    } else {
        let [nx, ny, nz] = rhox.shape();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let share = total_density[[i, j, k]] / divisor;
                    rhox[[i, j, k]] = share;
                    rhoy[[i, j, k]] = if has_y_dim { share } else { 0.0 };
                    rhoz[[i, j, k]] = if has_z_dim { share } else { 0.0 };
                }
            }
        }
    }
}

fn truncate_z_half(input: &Array3<f64>, nz_c: usize) -> Array3<f64> {
    let [nx, ny, _nz] = input.shape();
    let mut out = Array3::<f64>::zeros([nx, ny, nz_c]);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz_c {
                out[[i, j, k]] = input[[i, j, k]];
            }
        }
    }
    out
}

impl PSTDSolver {
    /// New.
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn new(
        mut config: PSTDConfig,
        grid: Grid,
        medium: &dyn Medium,
        source: GridSource,
    ) -> KwaversResult<Self> {
        config.validate_time_step()?;
        second_order_contract::validate(&config, medium, &source)?;
        let grid = Arc::new(grid);
        let nz_c = grid.nz / 2 + 1; // half-spectrum length for r2c z-axis
        if config.compatibility_mode == CompatibilityMode::Reference {
            config.spectral_correction.method = SpectralCorrectionMethod::Treeby2010;
        }

        // Density and sound speed come from the shared sampler, which
        // carries the homogeneous fast path. `c_ref` of these samples follows
        // the reference-speed policy FDTD shares (default `max(c0)`; #1865),
        // and the fold refuses a non-finite or non-positive cell, density too.
        let materials = MaterialFields::sample(medium, &grid);
        let c_ref = materials.reference_speed_with(config.reference_sound_speed)?;
        let (mut k_ops, kappa, k_max, _) = build_spectral_operators(&config, &grid, c_ref);
        let mut k_mag = compute_k_magnitude(&k_ops.kx, &k_ops.ky, &k_ops.kz);

        let _x_max: f64 = 0.0;
        let boundary: Option<Box<dyn kwavers_boundary::Boundary>> = match &config.boundary {
            BoundaryConfig::PML(pml_config) => {
                Some(Box::new(DomainPMLBoundary::new(pml_config.clone())?))
            }
            BoundaryConfig::CPML(cpml_config) => Some(Box::new(CPMLBoundary::new_with_time_step(
                cpml_config.clone(),
                &grid,
                c_ref,
                Some(config.dt),
            )?)),
            BoundaryConfig::None => None,
        };
        // Precompute split-field PML exp factors from the boundary's sigma profiles.
        // Populated once here; zero per-step allocation; `None` for non-CPML boundaries.
        let pml_exp = boundary.as_ref().and_then(|b| b.pml_exp_factors_owned());

        // The operators are built on the r2c half spectrum (z-axis: nz_c = nz/2+1);
        // |k| is even in kz, so those z-values are the complete independent set.
        let absorption =
            initialize_absorption_operators(&config, &grid, medium, &k_mag, k_max, c_ref)?;
        // Capture the raw |k| half-spectrum (r2c z-axis: nz_c = nz/2+1) BEFORE the
        // kappa cosine transform overwrites k_mag. Needed to build the broadband
        // residual-gas absorption spectral shape ĝ(c·|k|) on demand.
        let k_mag_half = truncate_z_half(&k_mag, nz_c);
        apply_kappa_cosine_transform(&mut k_mag, 0.5 * c_ref * config.dt);
        let source_kappa = k_mag;

        // Truncate kappa and source_kappa to the r2c half-spectrum.
        // kappa = sinc(c_ref·|k|·dt) is symmetric; source_kappa = cos(c_ref·|k|·dt/2) is
        // symmetric. Both are evaluated only for kz in [0, nz_c) during every solver step.
        // Truncating saves nx·ny·(nz/2-1)·8 bytes per array at construction time.
        // Also truncate the anti-aliasing filter to the r2c half-spectrum.
        // The filter is real-valued and symmetric (depends on |k|), so values at
        // kz ∈ [0, nz/2] (indices [0, nz_c)) are the complete independent set.
        if let Some(ref mut f) = k_ops.filter {
            *f = truncate_z_half(f, nz_c);
        }
        let field_arrays = crate::forward::pstd::data::initialize_field_arrays(&grid, medium)?;

        let (ddx_k_shift_pos, ddx_k_shift_neg) = generate_shift_1d(grid.nx, grid.dx);
        let (ddy_k_shift_pos, ddy_k_shift_neg) = generate_shift_1d(grid.ny, grid.dy);
        // Z-axis: generate full-length shifts, then truncate to nz_c = nz/2+1.
        // generate_shift_1d produces i·k·exp(±i·k·ds/2) for k in rfftfreq order
        // (indices [0, nz_c) cover non-negative kz exactly), so prefix truncation is exact.
        let (ddz_full_pos, ddz_full_neg) = generate_shift_1d(grid.nz, grid.dz);
        let ddz_k_shift_pos = ddz_full_pos
            .slice_with(&s![..nz_c])
            .unwrap()
            .to_contiguous();
        let ddz_k_shift_neg = ddz_full_neg
            .slice_with(&s![..nz_c])
            .unwrap()
            .to_contiguous();

        let shape = (grid.nx, grid.ny, grid.nz);
        let shape3 = [grid.nx, grid.ny, grid.nz];
        stability::validate(&config, &grid, c_ref, &materials.c0, absorption.as_ref())?;

        // The recorder holds the initial state plus one record per step, so
        // `nt` must leave room for that extra record. `nt` is caller input:
        // `usize::MAX` overflowed here, a panic under overflow checks and a
        // silent zero-length record buffer without them.
        let recorded_states = config.nt.checked_add(1).ok_or_else(|| {
            KwaversError::InvalidInput(format!(
                "PSTDConfig.nt = {} leaves no room for the initial record (nt + 1 overflows usize)",
                config.nt
            ))
        })?;
        let sensor_recorder =
            SensorRecorder::new(config.sensor_mask.as_ref(), shape, recorded_states)?;
        if let Some(tone) = &source.u_tone {
            tone.validate_clock(
                aequitas::systems::si::quantities::Time::from_base(config.dt),
                config.nt,
            )?;
        }
        let source_handler = SourceHandler::new(source, &grid)?;

        // Truncate kappa and source_kappa to the r2c half-spectrum. Every solver use,
        // the pressure and velocity source filters included, operates on the
        // half-spectrum only: nz_c = nz/2+1 rather than nz.
        // Saves: nx·ny·(nz/2-1)·8 bytes per array
        //   (≈1 MB/array at 64³, 8 MB at 128³, 66 MB at 256³).
        let kappa = truncate_z_half(&kappa, nz_c);
        let source_kappa = truncate_z_half(&source_kappa, nz_c);

        let config_dt = config.dt;

        let mut solver = Self {
            config,
            grid: grid.clone(),
            sensor_recorder,
            source_handler,
            dynamic_sources: Vec::new(),
            source_injection_modes: Vec::new(),
            temporal_sources: Vec::new(),
            time_step_index: 0,
            fft: kwavers_math::fft::get_fft_for_grid(grid.nx, grid.ny, grid.nz),
            kappa,
            source_kappa,
            filter: k_ops.filter,
            k_max,
            c_ref,
            mass_source_scale: {
                let n_dim = [grid.nx > 1, grid.ny > 1, grid.nz > 1]
                    .iter()
                    .filter(|&&d| d)
                    .count()
                    .max(1) as f64;
                let dx_min = grid.dx.min(grid.dy).min(grid.dz);
                2.0 * config_dt / (n_dim * c_ref * dx_min)
            },
            source_time_shift_samples: pstd_source_time_shift_samples(),
            source_gain: pstd_source_gain(),
            boundary,
            pml_exp,
            fields: WaveFields {
                p: field_arrays.p,
                ux: field_arrays.ux,
                uy: field_arrays.uy,
                uz: field_arrays.uz,
            },
            rhox: Array3::zeros(shape3),
            rhoy: Array3::zeros(shape3),
            rhoz: Array3::zeros(shape3),
            p_k: field_arrays.p_k,
            // Half-spectrum k-space buffers: r2c z-axis reduces nz → nz_c = nz/2+1.
            // ux_k is the shared velocity k-space scratch; uy_k and uz_k are eliminated
            // (Opt-8) — all three axes are processed sequentially, one buffer suffices.
            ux_k: leto::Array3::zeros([grid.nx, grid.ny, nz_c]),
            grad_k: leto::Array3::zeros([grid.nx, grid.ny, nz_c]),
            staggered_density: super::staggered_density::StaggeredDensity::new(&materials),
            materials,
            absorption,
            k_mag_half,
            residual_gas_absorption: None,
            kspace_operators: None,
            ddx_k_shift_pos,
            ddy_k_shift_pos,
            ddz_k_shift_pos,
            ddx_k_shift_neg,
            ddy_k_shift_neg,
            ddz_k_shift_neg,
            dpx: Array3::zeros(shape3),
            dpy: Array3::zeros(shape3),
            // dpz eliminated (Opt-12): dpx is reused for all three velocity gradient axes
            // and for the absorption L1 accumulator — axes are sequential, no overlap.
            div_u: Array3::zeros(shape3),
            div_ux: Array3::zeros(shape3),
            div_uy: Array3::zeros(shape3),
            div_uz: Array3::zeros(shape3),
            as_ctx: None,
            alpha_np_m: None, // allocated on demand by populate_alpha_np_m_at_frequency / set_alpha_np_m
            dirichlet_pml_bypass_x: Vec::new(),
            pml_bypass_plane_scratch: leto::Array3::zeros((0, grid.ny, grid.nz)),
            directional_filter: None,
        };

        if solver.config.kspace_method == KSpaceMethod::KSpaceSecondOrder {
            let k_grid = PSTDKSGrid::from_spatial_grid(&grid)?;
            solver.kspace_operators = Some(PSTDKSOperators::new(k_grid));
        }

        if solver.config.geometry == SolverGeometry::CylindricalAS {
            if grid.ny != 1 {
                return Err(KwaversError::InvalidInput(
                    "CylindricalAS requires ny = 1".into(),
                ));
            }
            solver.as_ctx = Some(AsContext::new(
                grid.nx,
                grid.nz,
                grid.dx,
                grid.dz,
                c_ref,
                config_dt,
                solver.ddx_k_shift_pos.clone(),
                solver.ddx_k_shift_neg.clone(),
            )?);
        }

        solver.source_handler.prepare_pressure_source_scaling(
            &grid,
            &solver.materials.c0,
            solver.config.dt,
        );
        solver.source_handler.prepare_velocity_source_scaling(
            &grid,
            &solver.materials.c0,
            solver.config.dt,
        )?;

        solver.source_handler.apply_initial_conditions(
            &mut solver.fields.p,
            &mut solver.div_u,
            &solver.materials.c0,
            &mut solver.fields.ux,
            &mut solver.fields.uy,
            &mut solver.fields.uz,
        );

        // Split the total density perturbation (rho = p0/c²) equally among the active
        // spatial dimensions.  For NZ=1 the z-divergence of uz is identically zero
        // (k_z = 0 under periodic DFT) and the z-directional PML profile is neutral
        // (sigma_z = 0; kernels.rs:52 early-returns set_neutral when n ≤ 1).  If rhoz
        // were initialised to p0/(3c²) it would never evolve, permanently contributing
        // a static pressure of p0/3 to the EOS (p = c²·(ρx+ρy+ρz)) and inflating the
        // RMS at every sensor after the acoustic wave has passed.  k-Wave's 2-D solver
        // uses only ρx and ρy (two-component split), so its pressure returns to zero;
        // the three-component kwavers split produces a spurious DC background instead.
        //
        // General rule: split among active dimensions only.
        //   3-D (nz > 1): ρx = ρy = ρz = ρ/3
        //   2-D (ny > 1, nz = 1): ρx = ρy = ρ/2, ρz = 0
        //   1-D (ny = 1, nz = 1): ρx = ρ,    ρy = ρz = 0
        let has_y_dim = solver.grid.ny > 1;
        let has_z_dim = solver.grid.nz > 1;
        let n_active = 1 + has_y_dim as usize + has_z_dim as usize;
        let divisor = n_active as f64;
        split_initial_density_components(
            &mut solver.rhox,
            &mut solver.rhoy,
            &mut solver.rhoz,
            &solver.div_u,
            divisor,
            has_y_dim,
            has_z_dim,
        );

        solver.initialize_ivp_and_dp0dt_velocity()?;

        Ok(solver)
    }

    /// Reset wave fields, boundary memory, recorder, and source handler in place
    /// to solve a new source configuration sharing the same `(Grid, Medium, dt)`
    /// without reallocating FFT plans, spectral operators, or material arrays.
    ///
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] if `nt + 1` overflows `usize`.
    /// - Propagates any [`KwaversError`] returned by source validation or setup.
    pub fn reset_for_source(&mut self, source: GridSource, nt: usize) -> KwaversResult<()> {
        let recorded_states = nt.checked_add(1).ok_or_else(|| {
            KwaversError::InvalidInput(format!(
                "PSTDConfig.nt = {nt} leaves no room for the initial record (nt + 1 overflows usize)"
            ))
        })?;
        if let Some(tone) = &source.u_tone {
            tone.validate_clock(
                aequitas::systems::si::quantities::Time::from_base(self.config.dt),
                nt,
            )?;
        }
        let mut source_handler = SourceHandler::new(source, &self.grid)?;
        source_handler.prepare_pressure_source_scaling(
            &self.grid,
            &self.materials.c0,
            self.config.dt,
        );
        source_handler.prepare_velocity_source_scaling(
            &self.grid,
            &self.materials.c0,
            self.config.dt,
        )?;

        if self.config.nt != nt {
            let shape = (self.grid.nx, self.grid.ny, self.grid.nz);
            self.sensor_recorder =
                SensorRecorder::new(self.config.sensor_mask.as_ref(), shape, recorded_states)?;
            self.config.nt = nt;
        } else {
            self.sensor_recorder.reset();
        }

        self.dynamic_sources.clear();
        self.source_injection_modes.clear();
        self.temporal_sources.clear();
        self.time_step_index = 0;

        self.fields.p.fill(0.0);
        self.fields.ux.fill(0.0);
        self.fields.uy.fill(0.0);
        self.fields.uz.fill(0.0);
        self.rhox.fill(0.0);
        self.rhoy.fill(0.0);
        self.rhoz.fill(0.0);
        self.div_u.fill(0.0);
        self.div_ux.fill(0.0);
        self.div_uy.fill(0.0);
        self.div_uz.fill(0.0);
        self.dirichlet_pml_bypass_x.clear();
        self.resize_pml_bypass_scratch();
        if let Some(operators) = self.kspace_operators.as_mut() {
            operators.reset_leapfrog();
        }
        if let Some(boundary) = self.boundary.as_mut() {
            if let Some(cpml) = boundary.as_any_mut().downcast_mut::<CPMLBoundary>() {
                cpml.reset();
            } else {
                *boundary = match &self.config.boundary {
                    BoundaryConfig::PML(pml_config) => {
                        Box::new(DomainPMLBoundary::new(pml_config.clone())?)
                    }
                    BoundaryConfig::CPML(cpml_config) => {
                        Box::new(CPMLBoundary::new_with_time_step(
                            cpml_config.clone(),
                            &self.grid,
                            self.c_ref,
                            Some(self.config.dt),
                        )?)
                    }
                    BoundaryConfig::None => unreachable!(),
                };
            }
        }

        self.source_handler = source_handler;
        self.source_handler.apply_initial_conditions(
            &mut self.fields.p,
            &mut self.div_u,
            &self.materials.c0,
            &mut self.fields.ux,
            &mut self.fields.uy,
            &mut self.fields.uz,
        );

        let has_y_dim = self.grid.ny > 1;
        let has_z_dim = self.grid.nz > 1;
        let n_active = 1 + has_y_dim as usize + has_z_dim as usize;
        split_initial_density_components(
            &mut self.rhox,
            &mut self.rhoy,
            &mut self.rhoz,
            &self.div_u,
            n_active as f64,
            has_y_dim,
            has_z_dim,
        );

        self.initialize_ivp_and_dp0dt_velocity()?;

        Ok(())
    }

    fn initialize_ivp_and_dp0dt_velocity(&mut self) -> KwaversResult<()> {
        if self.source_handler.has_initial_velocity() {
            return Ok(());
        }
        if self.source_handler.has_initial_pressure() {
            self.initialize_ivp_velocity()?;
        }
        if let Some(rate) = self.source_handler.initial_pressure_rate() {
            let expected_shape = [self.grid.nx, self.grid.ny, self.grid.nz];
            if rate.dp0dt.shape() != expected_shape {
                return Err(KwaversError::Config(
                    kwavers_core::error::ConfigError::InvalidValue {
                        parameter: "dp0dt".to_owned(),
                        value: format!("{:?}", rate.dp0dt.shape()),
                        constraint: format!("must match grid shape {expected_shape:?}"),
                    },
                ));
            }
            let (ux, uy, uz) = kwavers_source::dp0dt_to_initial_velocity_with_dt(
                &rate.dp0dt,
                [self.grid.dx, self.grid.dy, self.grid.dz],
                rate.rho0,
                rate.c0,
                rate.stagger_half_step,
                Some(self.config.dt),
            );
            for ((dst_x, dst_y, dst_z), (src_x, src_y, src_z)) in self
                .fields
                .ux
                .iter_mut()
                .zip(self.fields.uy.iter_mut())
                .zip(self.fields.uz.iter_mut())
                .map(|((x, y), z)| (x, y, z))
                .zip(
                    ux.iter()
                        .zip(uy.iter())
                        .zip(uz.iter())
                        .map(|((x, y), z)| (x, y, z)),
                )
            {
                *dst_x += *src_x;
                *dst_y += *src_y;
                *dst_z += *src_z;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
