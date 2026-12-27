use crate::forward::pstd::config::PSTDConfig;
use crate::forward::pstd::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::error::KwaversError;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;

fn construct(nt: usize) -> Result<PSTDSolver, KwaversError> {
    construct_with(PSTDConfig {
        nt,
        ..Default::default()
    })
}

fn construct_with(config: PSTDConfig) -> Result<PSTDSolver, KwaversError> {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).expect("valid 8^3 grid");
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    PSTDSolver::new(config, grid, &medium, GridSource::new_empty())
}

#[test]
fn a_step_count_with_no_room_for_the_initial_record_is_rejected() {
    // `nt + 1` recorded states: `usize::MAX` overflowed and panicked here.
    let Err(KwaversError::InvalidInput(message)) = construct(usize::MAX) else {
        panic!("nt = usize::MAX must be rejected as invalid input");
    };
    assert!(message.contains("PSTDConfig.nt"), "{message}");
    assert!(message.contains(&usize::MAX.to_string()), "{message}");
}

#[test]
fn the_largest_representable_step_count_is_accepted() {
    // The boundary: one below the limit leaves exactly room for the extra record.
    construct(usize::MAX - 1).expect("nt = usize::MAX - 1 leaves room for nt + 1 records");
}

/// `f64` prints zero as `0`, negative zero as `-0`, and the non-finite
/// values as `NaN`, `inf` and `-inf`; the refusal carries that text.
#[test]
fn a_time_step_that_is_not_finite_and_positive_is_rejected() {
    for (dt, printed) in [
        (0.0, "0"),
        (-0.0, "-0"),
        (-1.0e-7, "-0.0000001"),
        (f64::NAN, "NaN"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
    ] {
        let Err(KwaversError::InvalidInput(message)) = construct_with(PSTDConfig {
            dt,
            ..Default::default()
        }) else {
            panic!("dt = {dt} must be rejected as invalid input");
        };
        assert_eq!(
            message,
            format!("PSTDConfig.dt must be finite and positive; got {printed}")
        );
    }
}

/// The time step is checked before the step count, which the constructor
/// reads only when it sizes the recorder.
#[test]
fn the_time_step_is_checked_before_the_step_count() {
    let Err(KwaversError::InvalidInput(message)) = construct_with(PSTDConfig {
        nt: usize::MAX,
        dt: 0.0,
        ..Default::default()
    }) else {
        panic!("dt = 0 with nt = usize::MAX must be rejected as invalid input");
    };
    assert_eq!(message, "PSTDConfig.dt must be finite and positive; got 0");
}

#[test]
fn the_smallest_positive_time_step_is_accepted() {
    let solver = construct_with(PSTDConfig {
        dt: f64::MIN_POSITIVE,
        ..Default::default()
    })
    .expect("a finite positive dt passes the time step check");

    assert_eq!(solver.config.dt.to_bits(), f64::MIN_POSITIVE.to_bits());
}

/// `seed_ivp_from_pressure` reads `dt` again, after the constructor
/// checked it. Only code of this crate can change `config`, and the check
/// the seeding runs is the constructor's, with the same message.
#[test]
fn seeding_the_initial_velocity_refuses_a_time_step_that_is_not_finite_and_positive() {
    let mut solver =
        construct_with(PSTDConfig::default()).expect("the default configuration builds");
    solver.config.dt = 0.0;

    let Err(KwaversError::InvalidInput(message)) = solver.seed_ivp_from_pressure() else {
        panic!("a zero dt must be rejected as invalid input");
    };

    assert_eq!(message, "PSTDConfig.dt must be finite and positive; got 0");
}

#[test]
fn reset_for_source_matches_fresh_solver_across_sources_and_nt() {
    use crate::forward::pstd::config::PowerLawDispersion;
    use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
    use kwavers_source::SourceMode;
    use leto::{Array2, Array3};

    let grid = Grid::new(12, 12, 12, 1e-3, 1e-3, 1e-3).expect("valid 12^3 grid");
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.1,
        &grid,
    );
    let make_source = |pos: [usize; 3], nt: usize| {
        let mut p_mask = Array3::from_elem([12, 12, 12], 0.0);
        p_mask[pos] = 1.0;
        let sig = Array2::from_shape_fn(
            [1, nt],
            |[_, t]| {
                if t < 6 {
                    (t as f64 * 0.5).sin()
                } else {
                    0.0
                }
            },
        );
        GridSource {
            p_mask: Some(p_mask),
            p_signal: Some(sig),
            p_mode: SourceMode::Additive,
            ..Default::default()
        }
    };
    let config = PSTDConfig {
        dt: 2e-7,
        nt: 10,
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: Some(0.5),
            alpha_power: 1.1,
        },
        power_law_dispersion: PowerLawDispersion::Omitted,
        ..Default::default()
    };

    let mut reused = PSTDSolver::new(
        config.clone(),
        grid.clone(),
        &medium,
        make_source([4, 5, 6], 10),
    )
    .expect("initial solver builds");
    for _ in 0..10 {
        reused.step_forward().expect("first run step succeeds");
    }

    let second_nt = 14;
    let second_src = make_source([7, 4, 5], second_nt);
    reused
        .reset_for_source(second_src.clone(), second_nt)
        .expect("reset_for_source succeeds");
    let mut fresh = PSTDSolver::new(
        PSTDConfig {
            nt: second_nt,
            ..config
        },
        grid,
        &medium,
        second_src,
    )
    .expect("fresh solver builds");

    for _ in 0..second_nt {
        reused.step_forward().expect("reused step succeeds");
        fresh.step_forward().expect("fresh step succeeds");
    }

    let max_diff = reused
        .fields
        .p
        .iter()
        .zip(fresh.fields.p.iter())
        .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(
        max_diff < 1e-13,
        "reset_for_source diverged from fresh solver: max_diff={max_diff:e}"
    );
    assert_eq!(reused.config.nt, second_nt);
}

#[test]
fn reset_for_source_rejects_invalid_source_without_mutating_solver() {
    use leto::Array2;

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).expect("valid 8^3 grid");
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let config = PSTDConfig {
        dt: 2e-7,
        nt: 6,
        ..Default::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty())
        .expect("initial solver builds");
    solver.set_dirichlet_pml_bypass_x(vec![1, 2]);
    solver.fields.p[[2, 3, 4]] = 42.0;
    solver.time_step_index = 3;

    let invalid = GridSource {
        p_signal: Some(Array2::zeros([1, 4])),
        p_mask: None,
        ..Default::default()
    };
    let err = solver
        .reset_for_source(invalid, 10)
        .expect_err("p_signal without p_mask must fail");
    assert!(
        matches!(err, KwaversError::Validation(_)),
        "expected validation error, got {err:?}"
    );
    assert_eq!(solver.config.nt, 6);
    assert_eq!(solver.time_step_index, 3);
    assert_eq!(solver.fields.p[[2, 3, 4]], 42.0);
    assert_eq!(solver.dirichlet_pml_bypass_x, vec![1, 2]);
    assert_eq!(solver.pml_bypass_plane_scratch.shape(), [2, 8, 8]);
}

#[test]
fn reset_for_source_clears_pml_bypass_and_second_order_leapfrog_state() {
    use crate::forward::pstd::config::{BoundaryConfig, KSpaceMethod};
    use leto::Array3;

    let n = 8usize;
    let dx = 1e-3;
    let dt = 8.0 * dx / (36.0 * SOUND_SPEED_WATER_SIM);
    let grid = Grid::new(n, n, n, dx, dx, dx).expect("valid 8^3 grid");
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let make_ivp = |amp: f64| {
        let wave = core::f64::consts::TAU * 2.0 / n as f64;
        let p0 = Array3::from_shape_fn([n, n, n], |[i, _, _]| amp * (wave * i as f64).cos());
        GridSource {
            p0: Some(p0),
            ..GridSource::new_empty()
        }
    };
    let config = PSTDConfig {
        dt,
        nt: 3,
        boundary: BoundaryConfig::None,
        kspace_method: KSpaceMethod::KSpaceSecondOrder,
        smooth_sources: false,
        ..Default::default()
    };

    let mut reused =
        PSTDSolver::new(config.clone(), grid.clone(), &medium, make_ivp(1.0)).expect("reused");
    reused.set_dirichlet_pml_bypass_x(vec![0, n - 1]);
    reused.step_forward().expect("step 1");
    reused.step_forward().expect("step 2");
    assert!(reused
        .kspace_operators
        .as_ref()
        .is_some_and(|ops| ops.previous_pressure().is_some()));

    let second = make_ivp(2.5);
    reused
        .reset_for_source(second.clone(), 4)
        .expect("reset_for_source succeeds");
    assert!(reused.dirichlet_pml_bypass_x.is_empty());
    assert_eq!(reused.pml_bypass_plane_scratch.shape(), [0, n, n]);
    assert!(reused
        .kspace_operators
        .as_ref()
        .is_some_and(|ops| ops.previous_pressure().is_none()));

    let mut fresh =
        PSTDSolver::new(PSTDConfig { nt: 4, ..config }, grid, &medium, second).expect("fresh");
    for _ in 0..3 {
        reused.step_forward().expect("reused step");
        fresh.step_forward().expect("fresh step");
    }
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                assert_eq!(
                    reused.fields.p[[i, j, k]].to_bits(),
                    fresh.fields.p[[i, j, k]].to_bits(),
                    "second-order mismatch at ({i},{j},{k})"
                );
            }
        }
    }
}

/// Pure `dp0dt` and combined `p0 + dp0dt` standing waves must match the exact
/// analytic solution `p(t) = p0·cos(ωt) + (dp0dt/ω)·sin(ωt)` to machine
/// precision over 50 steps at CFL = 0.3 (kwavers#1579).
#[test]
fn dp0dt_and_combined_p0_dp0dt_match_exact_standing_wave() {
    use crate::forward::pstd::config::BoundaryConfig;
    use kwavers_source::InitialPressureRate;
    use leto::Array3;
    use std::f64::consts::TAU;

    let nx = 16;
    let ny = 4;
    let nz = 4;
    let dx = 1.0e-3;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let dt = 0.3 * dx / c0;
    let nt = 50;

    let grid = Grid::new(nx, ny, nz, dx, dx, dx).expect("grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    // k / k_Nyq = 0.5 -> mode m = 4 on nx = 16
    let m = 4.0_f64;
    let kx = TAU * m / (nx as f64 * dx);
    let omega = c0 * kx;
    let dp0dt_amp = omega; // so dp0dt / omega = 1.0 Pa

    let mut mode = Array3::<f64>::zeros([nx, ny, nz]);
    for i in 0..nx {
        let val = (kx * i as f64 * dx).cos();
        for j in 0..ny {
            for k in 0..nz {
                mode[[i, j, k]] = val;
            }
        }
    }

    let config = PSTDConfig {
        nt,
        dt,
        boundary: BoundaryConfig::None,
        ..Default::default()
    };

    for (p0_amp, label) in [(0.0, "pure dp0dt"), (1.0, "combined p0 + dp0dt")] {
        let source = GridSource {
            p0: (p0_amp != 0.0).then(|| mode.mapv(|v| p0_amp * v)),
            dp0dt: Some(InitialPressureRate {
                dp0dt: mode.mapv(|v| dp0dt_amp * v),
                rho0,
                c0,
                stagger_half_step: true,
            }),
            ..GridSource::default()
        };
        let mut solver =
            PSTDSolver::new(config.clone(), grid.clone(), &medium, source).expect(label);
        let mut max_err = 0.0_f64;
        for step in 1..=nt {
            solver.step_forward().expect("step_forward");
            let t = step as f64 * dt;
            let expected_amp = p0_amp * (omega * t).cos() + (dp0dt_amp / omega) * (omega * t).sin();
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let expected = expected_amp * mode[[i, j, k]];
                        let err = (solver.fields.p[[i, j, k]] - expected).abs();
                        max_err = max_err.max(err);
                    }
                }
            }
        }
        assert!(
            max_err < 1.0e-12,
            "{label}: relative max error {max_err:e} exceeds 1e-12"
        );
    }
}

#[test]
fn dp0dt_shape_mismatch_and_second_order_contract_are_rejected() {
    use crate::forward::pstd::config::{BoundaryConfig, KSpaceMethod};
    use kwavers_source::InitialPressureRate;
    use leto::Array3;
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).expect("grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);

    let bad_source = GridSource {
        dp0dt: Some(InitialPressureRate {
            dp0dt: Array3::zeros([4, 8, 8]),
            rho0: 1000.0,
            c0: 1500.0,
            stagger_half_step: true,
        }),
        ..GridSource::default()
    };
    let err = PSTDSolver::new(PSTDConfig::default(), grid.clone(), &medium, bad_source)
        .expect_err("shape mismatch must fail");
    assert!(
        matches!(err, kwavers_core::error::KwaversError::Config(_)),
        "expected Config error, got {err:?}"
    );

    let valid_source = GridSource {
        dp0dt: Some(InitialPressureRate {
            dp0dt: Array3::from_elem([8, 8, 8], 1.0),
            rho0: 1000.0,
            c0: 1500.0,
            stagger_half_step: true,
        }),
        ..GridSource::default()
    };
    let second_order_cfg = PSTDConfig {
        kspace_method: KSpaceMethod::KSpaceSecondOrder,
        boundary: BoundaryConfig::None,
        ..Default::default()
    };
    let err = PSTDSolver::new(second_order_cfg, grid, &medium, valid_source)
        .expect_err("KSpaceSecondOrder must reject dp0dt");
    assert!(
        matches!(
            err,
            kwavers_core::error::KwaversError::FeatureNotAvailable(_)
        ),
        "expected FeatureNotAvailable, got {err:?}"
    );
}

#[test]
fn fdtd_applies_dp0dt_initial_velocity_instead_of_dropping_it() {
    use crate::forward::fdtd::{FdtdConfig, FdtdSolver, KSpaceCorrectionMode};
    use kwavers_source::InitialPressureRate;
    use leto::Array3;
    use std::f64::consts::TAU;

    let (nx, ny, nz) = (16, 4, 4);
    let dx = 1.0e-3;
    let c0 = 1500.0;
    let rho0 = 1000.0;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(nx, ny, nz, dx, dx, dx).expect("grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    let kx = TAU * 2.0 / (nx as f64 * dx);
    let omega = c0 * kx;
    let mut dp0dt = Array3::<f64>::zeros([nx, ny, nz]);
    for i in 0..nx {
        let val = omega * (kx * i as f64 * dx).cos();
        for j in 0..ny {
            for k in 0..nz {
                dp0dt[[i, j, k]] = val;
            }
        }
    }

    let source = GridSource {
        dp0dt: Some(InitialPressureRate {
            dp0dt,
            rho0,
            c0,
            stagger_half_step: true,
        }),
        ..GridSource::default()
    };
    let config = FdtdConfig {
        nt: 10,
        dt,
        kspace_correction: KSpaceCorrectionMode::Spectral,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, source).expect("fdtd solver");
    solver.step_forward().expect("fdtd step_forward");
    let interior_p = solver.fields.p[[nx / 2, ny / 2, nz / 2]];
    let expected_p = (omega * dt).sin();
    assert!(
        (interior_p - expected_p).abs() < 5.0e-3,
        "expected FDTD dp0dt first-step interior p ~{expected_p}, got {interior_p}"
    );
}

#[test]
fn direct_pstd_solver_records_nt_plus_one_for_ivp_and_nt_for_time_varying() {
    use leto::Array3;
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let mut sensor_mask = Array3::<bool>::from_elem([8, 8, 8], false);
    sensor_mask[[4, 4, 4]] = true;
    let nt = 4;

    // IVP (p0): direct PSTDSolver::new allocates nt + 1 slots and records p0 plus nt steps.
    let mut p0 = Array3::<f64>::zeros([8, 8, 8]);
    p0[[4, 4, 4]] = 5.0;
    let mut ivp = PSTDSolver::new(
        PSTDConfig {
            nt,
            dt: 1.5e-7,
            sensor_mask: Some(sensor_mask.clone()),
            ..Default::default()
        },
        grid.clone(),
        &medium,
        GridSource {
            p0: Some(p0),
            ..Default::default()
        },
    )
    .expect("ivp pstd solver");
    ivp.run_orchestrated(nt).expect("ivp run");
    let ivp_view = ivp.recorded_pressure_view().expect("ivp pressure view");
    assert_eq!(ivp_view.shape(), [1, nt + 1]);
    assert_eq!(ivp_view[[0, 0]], 5.0);

    // Time-varying p_source (no p0): column 0 is after step 1, total nt columns.
    let mut p_mask = Array3::<f64>::zeros([8, 8, 8]);
    p_mask[[4, 4, 4]] = 1.0;
    let p_signal = leto::Array2::<f64>::from_elem([1, nt], 1.0);
    let mut tv = PSTDSolver::new(
        PSTDConfig {
            nt,
            dt: 1.5e-7,
            sensor_mask: Some(sensor_mask),
            ..Default::default()
        },
        grid,
        &medium,
        GridSource {
            p_mask: Some(p_mask),
            p_signal: Some(p_signal),
            ..Default::default()
        },
    )
    .expect("time-varying pstd solver");
    tv.run_orchestrated(nt).expect("time-varying run");
    let tv_view = tv.recorded_pressure_view().expect("tv pressure view");
    assert_eq!(tv_view.shape(), [1, nt]);
}
