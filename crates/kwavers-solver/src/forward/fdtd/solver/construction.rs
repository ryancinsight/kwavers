//! `GenericFdtdSolver::new` constructor.
//!
//! Validates spatial order, builds central-difference and staggered-grid
//! operators, precomputes per-cell material properties (`ρ₀`, `c₀`,
//! `ρ₀·c₀²`), prepares the source handler, optionally constructs k-space
//! correction operators, applies initial pressure/velocity conditions,
//! and pre-allocates Westervelt and divergence/gradient scratch buffers.

use leto::Array3;
use log::info;

use super::{
    time_contract::{SpatialLimit, TimeStepContract},
    GenericFdtdSolver,
};
use kwavers_core::constants::fundamental::DENSITY_WATER_NOMINAL;
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_field::wave::WaveFields;
use kwavers_grid::Grid;
use kwavers_math::numerics::operators::differential::summation_by_parts::SummationByPartsOperator;
use kwavers_medium::{material_fields::MaterialFields, Medium};
use kwavers_receiver::recorder::config::RecordingMode;
use kwavers_receiver::recorder::simple::SensorRecorder;
use kwavers_source::grid_source::GridSource;
use leto_ops::StaggeredLeapfrog3D;

use super::super::absorption::{PowerLawRelaxationSettings, RelaxationAbsorption, SplatAbsorption};
use super::super::config::{
    FdtdAbsorption, FdtdConfig, FdtdDerivative, KSpaceCorrectionMode, TemporalScheme,
};
use super::super::drp_derivative::DrpDerivative;
use super::super::kspace_correction::KSpaceFdtdOperators;
use super::super::source_handler::SourceHandler;
use crate::geometry::SolverGeometry;
use kwavers_grid::operators::DrpCoefficientSet;
use kwavers_medium::absorption::SplatCalibrationContext;
use kwavers_physics::acoustics::mechanics::acoustic_wave::AcousticSpatialOrder;

mod support;

impl GenericFdtdSolver<Array3<f64>> {
    /// Create a new FDTD solver
    /// # Errors
    /// - Returns [`crate::KwaversError::Config`] if the precondition for a Config-class constraint is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(
        config: FdtdConfig,
        grid: &Grid,
        medium: &dyn Medium,
        source: GridSource,
    ) -> KwaversResult<Self> {
        Self::new_with_recording(config, grid, medium, source, None, &[])
    }

    /// Create an FDTD solver with the requested pressure recording.
    ///
    /// Explicit indices select the sensor rows in caller order. Otherwise
    /// the configuration mask selects the rows. Pressure statistics are
    /// controlled by the recording modes in either case.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid solver inputs, invalid recorder selection,
    /// or a time-step count that cannot include the initial pressure sample.
    ///
    /// # Panics
    ///
    /// Panics if pressure-rate initialization encounters a noncontiguous velocity field.
    pub fn new_with_recording(
        config: FdtdConfig,
        grid: &Grid,
        medium: &dyn Medium,
        source: GridSource,
        ordered_indices: Option<&[(usize, usize, usize)]>,
        recording_modes: &[RecordingMode],
    ) -> KwaversResult<Self> {
        config.validate_yoshida_propagation()?;
        config.validate_gpu_propagation()?;
        info!("Initializing FDTD solver with config: {:?}", config);

        let spatial_order = config.spatial_order;
        let leapfrog_operator = StaggeredLeapfrog3D::new(
            config.spatial_order,
            leto_ops::application::diff::Spacing3::new(
                aequitas::systems::si::quantities::Length::from_base(grid.dx),
                aequitas::systems::si::quantities::Length::from_base(grid.dy),
                aequitas::systems::si::quantities::Length::from_base(grid.dz),
            ),
        )?;
        // The collocated pair needs the grid shape, not just the spacing: a
        // summation-by-parts boundary block only exists where it fits, and an
        // axis too short for the requested order falls back to one that does.
        let conservative_operator = SummationByPartsOperator::new(
            config.spatial_order,
            [grid.nx, grid.ny, grid.nz],
            [grid.dx, grid.dy, grid.dz],
        )?;

        if let Some(tone) = &source.u_tone {
            tone.validate_clock(
                aequitas::systems::si::quantities::Time::from_base(config.dt),
                config.nt,
            )?;
        }
        let source_handler = SourceHandler::new(source, grid)?;
        let shape = (grid.nx, grid.ny, grid.nz);
        let expected_samples = config.nt.checked_add(1).ok_or_else(|| {
            KwaversError::Config(ConfigError::InvalidValue {
                parameter: "nt".to_owned(),
                value: config.nt.to_string(),
                constraint: "nt plus the initial sample must fit a usize".to_owned(),
            })
        })?;
        let sensor_recorder = match ordered_indices {
            Some(indices) => SensorRecorder::with_ordered_modes(
                indices,
                shape,
                expected_samples,
                recording_modes,
            )?,
            None => SensorRecorder::with_modes(
                config.sensor_mask.as_ref(),
                shape,
                expected_samples,
                recording_modes,
            )?,
        };

        // Initialize fields
        let mut fields = WaveFields::new(shape);

        // Sample the medium's full acoustic property set once: density, sound
        // speed, power-law coefficient and exponent, and B/A. The absorption
        // path below needs the coefficient *and* the exponent, which is why
        // this samples the whole set rather than the two properties the
        // lossless update happens to use.
        let mut materials = MaterialFields::sample(medium, grid);
        // A run-level power law replaces the medium's coefficient and exponent
        // at every voxel before anything reads them, so the lossless check,
        // the Yoshida gate and the relaxation fit all see the law that runs.
        if let Some(law) = config.absorption.uniform_power_law() {
            materials.alpha0.fill(law.alpha0_np_m());
            materials.alpha_power.fill(law.alpha_power);
        }

        if config.temporal_scheme == TemporalScheme::Yoshida4
            && matches!(config.absorption, FdtdAbsorption::PowerLawRelaxation { .. })
            && !materials.is_lossless()
        {
            return Err(FdtdConfig::yoshida_incompatible(
                "active relaxation absorption",
            ));
        }

        // CFL gate (#1358): refuse a time step past the scheme's stability
        // limit before any stepping machinery is built on it. The limit is
        // the one of the spatial operator that actually runs:
        //
        // - the κ-corrected spectral operator (k-space mode) is bounded by
        //   `2/(c_ref·k_max)·asin(c_ref/c_max)` (k-Wave `checkStability`), not
        //   by any finite-difference stencil;
        // - the staggered stencil limit comes from the leapfrog coefficients,
        //   the collocated one from its tabulated limits, the same split
        //   `max_stable_dt` applies.
        //
        // The stencil limit is evaluated at the grid's *effective*
        // dimensionality and spacing, over the axes longer than one cell. A
        // singleton axis carries no modes (its discrete gradient is
        // identically zero), so a (64, 1, 1) line grid has the 1D limit on
        // `dx`, whatever `dy` and `dz` are.
        //
        // The stability gate's `c_max` is the maximum of the sampled `c0`;
        // the κ operators' `c_ref` follows the reference-speed policy PSTD
        // shares (default the maximum, so both coincide; #1865). Both folds
        // refuse a NaN, infinite or non-positive cell, which `f64::max` would
        // drop, and so does the density field's.
        let c_max = materials.reference_speed()?;
        let kspace_reference_speed = (config.kspace_correction == KSpaceCorrectionMode::Spectral)
            .then(|| materials.reference_speed_with(config.reference_sound_speed))
            .transpose()?;
        let spatial_limit = if let Some(c_ref) = kspace_reference_speed {
            SpatialLimit::kspace(c_ref, grid)
        } else if config.staggered_grid {
            let dimensions = [grid.nx, grid.ny, grid.nz]
                .iter()
                .filter(|&&n| n > 1)
                .count()
                .max(1);
            SpatialLimit::stencil(leapfrog_operator.cfl_limit(dimensions), grid)
        } else {
            SpatialLimit::stencil(
                AcousticSpatialOrder::from_usize(spatial_order)?.cfl_limit(),
                grid,
            )
        };
        let time_contract = TimeStepContract::new(&config, spatial_limit, c_max);
        time_contract.validate(&config, config.dt)?;

        // Pre-compute rho * c^2 element-wise
        let mut rho_c_squared = Array3::<f64>::zeros(shape);
        support::fill_rho_c_squared(&mut rho_c_squared, &materials.rho0, &materials.c0);

        // Fit the relaxation spectrum when an absorbing model is configured.
        // A lossless medium under an absorbing configuration is not an error --
        // the fit yields zero-strength arms -- but it wastes memory fields, so
        // the state is skipped entirely.
        let absorption =
            match PowerLawRelaxationSettings::from_config(&config.absorption, config.dt) {
                Some(settings) if !materials.is_lossless() => {
                    Some(RelaxationAbsorption::new(&materials, &settings)?)
                }
                _ => None,
            };

        // Effective dimension: the count of axes that carry a wave.
        // Degenerate axes must be trailing (a 2D run is nz == 1) —
        // the SPLAT symbols and the DRP transverse sums are both
        // built on the first `dimension` axes.
        let shape_axes = [grid.nx, grid.ny, grid.nz];
        let dimension = shape_axes.iter().filter(|&&n| n > 1).count();
        let degenerate_trailing = shape_axes[..dimension.min(3)].iter().all(|&n| n > 1)
            && shape_axes[dimension.min(3)..].iter().all(|&n| n == 1);
        let uniform_spacing = (grid.dx - grid.dy).abs() <= 1e-9 * grid.dx
            && (grid.dx - grid.dz).abs() <= 1e-9 * grid.dx;

        // DRP derivative (Pinton 2026): the coefficient set is
        // selected from the shipped tables by dimension and Courant
        // zone — automated selection, no call-site choice — and its
        // Eq. (12) constraint is re-verified against this run's own
        // r inside `DrpCoefficientSet::from_table`. Under Yoshida4
        // the binding sub-step is |w0|·dt with |w0| ≈ 1.7025, so the
        // zone and the check use r_eff = 1.7025·r.
        let drp_operator = match config.derivative {
            FdtdDerivative::Drp => {
                let refuse = |parameter: &str, value: String, constraint: &str| {
                    KwaversError::Config(ConfigError::InvalidValue {
                        parameter: parameter.to_owned(),
                        value,
                        constraint: constraint.to_owned(),
                    })
                };
                if !config.staggered_grid {
                    return Err(refuse(
                        "derivative",
                        "drp".to_owned(),
                        "DRP derivative requires the staggered grid",
                    ));
                }
                if config.geometry != SolverGeometry::Cartesian3D {
                    return Err(refuse(
                        "derivative",
                        "drp".to_owned(),
                        "DRP derivative requires Cartesian geometry",
                    ));
                }
                if config.kspace_correction == KSpaceCorrectionMode::Spectral {
                    return Err(refuse(
                        "derivative",
                        "drp".to_owned(),
                        "DRP derivative is bypassed by the spectral k-space \
                         correction; the two cannot be combined",
                    ));
                }
                if !uniform_spacing {
                    return Err(refuse(
                        "derivative",
                        "drp".to_owned(),
                        "DRP coefficient tables assume uniform spacing \
                         (dx = dy = dz)",
                    ));
                }
                if !degenerate_trailing {
                    return Err(refuse(
                        "derivative",
                        "drp".to_owned(),
                        "DRP requires degenerate axes to be trailing \
                         (a 2D run has nz = 1)",
                    ));
                }
                let mut r = c_max * config.dt / grid.dx;
                if config.temporal_scheme == super::super::config::TemporalScheme::Yoshida4 {
                    r *= 1.7025;
                }
                // Automated class selection: the one-class set is
                // the default; where its Courant zone has no
                // feasible shipped set (d=3, r in (0.25, 0.35] —
                // see the table's coverage note), the two-class
                // set for the zone is selected instead. Both are
                // certified under the same procedure; the choice
                // is a regime fact, not a call-site preference.
                let set = DrpCoefficientSet::from_table(
                    dimension,
                    kwavers_grid::operators::DrpStencilClass::OneRhombus,
                    r,
                )
                .or_else(|_| {
                    DrpCoefficientSet::from_table(
                        dimension,
                        kwavers_grid::operators::DrpStencilClass::TwoRhombus,
                        r,
                    )
                })?;
                Some(DrpDerivative::new(set, grid.dx, shape_axes)?)
            }
            FdtdDerivative::Taylor => None,
        };

        // SPLAT absorption (Pinton 2026): calibrated per material
        // under an explicit grid-dependent context. Like the
        // relaxation state, a lossless medium skips the state
        // entirely (its filter would be the identity).
        let splat_absorption = match config.absorption {
            FdtdAbsorption::Splat {
                band_min_hz,
                band_max_hz,
            } => {
                let refuse = |parameter: &str, constraint: &str| {
                    KwaversError::Config(ConfigError::InvalidValue {
                        parameter: parameter.to_owned(),
                        value: "splat".to_owned(),
                        constraint: constraint.to_owned(),
                    })
                };
                if !config.staggered_grid {
                    return Err(refuse(
                        "absorption",
                        "SPLAT absorption requires the staggered grid",
                    ));
                }
                if config.enable_gpu_acceleration {
                    return Err(refuse(
                        "absorption",
                        "SPLAT absorption is not implemented on the GPU path",
                    ));
                }
                if config.kspace_correction == KSpaceCorrectionMode::Spectral {
                    return Err(refuse(
                        "absorption",
                        "SPLAT absorption is not combined with the spectral \
                         k-space correction",
                    ));
                }
                if config.enable_nonlinear {
                    return Err(refuse(
                        "absorption",
                        "SPLAT absorption is not combined with the nonlinear \
                         (Westervelt) update",
                    ));
                }
                if config.temporal_scheme == super::super::config::TemporalScheme::Yoshida4 {
                    return Err(refuse(
                        "absorption",
                        "SPLAT calibration is per-step-h; Yoshida4 sub-steps \
                         have different h and would need their own \
                         calibrations",
                    ));
                }
                if !uniform_spacing || !degenerate_trailing {
                    return Err(refuse(
                        "absorption",
                        "SPLAT symbols assume uniform spacing and trailing \
                         degenerate axes (a 2D run has nz = 1)",
                    ));
                }
                if materials.is_lossless() {
                    None
                } else {
                    let context = SplatCalibrationContext {
                        band_min_hz,
                        band_max_hz,
                        dx_m: grid.dx,
                        dt_s: config.dt,
                        dimension,
                    };
                    Some(SplatAbsorption::new(&materials, context)?)
                }
            }
            _ => None,
        };

        // Precompute k-Wave compatible pressure and velocity source scaling
        let mut source_handler = source_handler;
        source_handler.prepare_pressure_source_scaling(grid, &materials.c0, config.dt);
        source_handler.prepare_velocity_source_scaling(grid, &materials.c0, config.dt)?;

        // Initialize k-space correction operators when requested.
        let mut kspace_ops = kspace_reference_speed.map(|c_ref| {
            KSpaceFdtdOperators::new(
                grid.nx, grid.ny, grid.nz, grid.dx, grid.dy, grid.dz, c_ref, config.dt,
            )
        });

        // Apply initial conditions (p0, u0) — mirrors PSTD solver behaviour
        let mut rho_init = Array3::zeros(shape);
        source_handler.apply_initial_conditions(
            &mut fields.p,
            &mut rho_init,
            &materials.c0,
            &mut fields.ux,
            &mut fields.uy,
            &mut fields.uz,
        );
        // Note: FDTD uses a single rho field so no split needed (cf. PSTD rhox/rhoy/rhoz)

        if source_handler.has_initial_pressure()
            && !source_handler.has_initial_velocity()
            && matches!(config.kspace_correction, KSpaceCorrectionMode::Spectral)
        {
            let rho0_ref = if materials.rho0.is_empty() {
                DENSITY_WATER_NOMINAL
            } else {
                materials.rho0.iter().copied().sum::<f64>() / (materials.rho0.len()) as f64
            };
            let Some(kspace_ops) = kspace_ops.as_mut() else {
                return Err(KwaversError::Config(ConfigError::InvalidValue {
                    parameter: "kspace_correction".to_owned(),
                    value: "spectral".to_owned(),
                    constraint:
                        "spectral k-space correction requires precomputed k-space operators"
                            .to_owned(),
                }));
            };
            kspace_ops.initialize_ivp_velocity(
                &fields.p,
                config.dt,
                rho0_ref,
                &mut fields.ux,
                &mut fields.uy,
                &mut fields.uz,
            )?;
        }

        if !source_handler.has_initial_velocity() {
            if let Some(rate) = source_handler.initial_pressure_rate() {
                let expected_shape = [grid.nx, grid.ny, grid.nz];
                if rate.dp0dt.shape() != expected_shape {
                    return Err(KwaversError::Config(ConfigError::InvalidValue {
                        parameter: "dp0dt".to_owned(),
                        value: format!("{:?}", rate.dp0dt.shape()),
                        constraint: format!("must match grid shape {expected_shape:?}"),
                    }));
                }
                let (ux, uy, uz) = kwavers_source::dp0dt_to_initial_velocity_with_dt(
                    &rate.dp0dt,
                    [grid.dx, grid.dy, grid.dz],
                    rate.rho0,
                    rate.c0,
                    rate.stagger_half_step,
                    Some(config.dt),
                );
                for (dst, src) in fields
                    .ux
                    .as_slice_mut()
                    .expect("FDTD velocity-x field must be contiguous")
                    .iter_mut()
                    .zip(ux.iter())
                {
                    *dst += *src;
                }
                for (dst, src) in fields
                    .uy
                    .as_slice_mut()
                    .expect("FDTD velocity-y field must be contiguous")
                    .iter_mut()
                    .zip(uy.iter())
                {
                    *dst += *src;
                }
                for (dst, src) in fields
                    .uz
                    .as_slice_mut()
                    .expect("FDTD velocity-z field must be contiguous")
                    .iter_mut()
                    .zip(uz.iter())
                {
                    *dst += *src;
                }
            }
        }

        // Precompute nonlinear medium property arrays (only when nonlinear mode is on)
        let (p_prev, nl_scratch, nl_coeff) = if config.enable_nonlinear {
            // β = 1 + B/(2A), from the sampled B/A field; c² likewise from the
            // sampled sound speed. Both were previously re-read from the medium
            // through per-point trait calls even though the same values had
            // just been sampled.
            let beta = materials.nonlinearity.mapv(|bn| bn.mul_add(0.5, 1.0));
            let c2 = materials.c0.mapv(|c| c * c);
            // Precompute β/(ρ₀·c₀²) for the first-order pressure-rate correction.
            let mut nl = Array3::<f64>::zeros(shape);
            support::fill_nonlinear_coeff(&mut nl, &beta, &materials.rho0, &c2);
            (
                Some(Array3::<f64>::zeros(shape)),
                Some(Array3::<f64>::zeros(shape)),
                Some(nl),
            )
        } else {
            (None, None, None)
        };

        let staggered_density = kwavers_medium::material_fields::StaggeredDensity::new(&materials);

        Ok(Self {
            config,
            time_contract,
            grid: grid.clone(),
            conservative_operator,
            leapfrog_operator,
            cpml_boundary: None,
            spatial_order,
            gpu_accelerator: None,
            source_handler,
            dynamic_sources: Vec::new(),
            source_injection_modes: Vec::new(),
            temporal_sources: Vec::new(),
            boundary_samples: Vec::new(),
            sensor_recorder,
            time_step_index: 0,
            fields,
            materials,
            rho_c_squared,
            absorption,
            drp_operator,
            splat_absorption,
            p_prev,
            nl_scratch,
            nl_coeff,
            kspace_ops,
            // Pre-allocate divergence scratch buffers — one-time cost; zero per-step alloc
            dvx_scratch: Array3::<f64>::zeros(shape),
            dvy_scratch: Array3::<f64>::zeros(shape),
            divergence_scratch: Array3::<f64>::zeros(shape),
            staggered_density,
        })
    }
}
