use super::{Grid, GridSource, HomogeneousMedium, KwaversError, PSTDConfig, PSTDSolver};
use crate::forward::pstd::config::{BoundaryConfig, KSpaceMethod};
use crate::multiphysics::residual_gas_coupling::BubblyMediumProps;
use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
use kwavers_boundary::{CPMLConfig, DomainPmlConfig};
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_signal::NullSignal;
use kwavers_source::{GridVelocityTone, PointSource, SourceMode, VelocityTonePoint};
use leto::{Array2, Array3};
use std::sync::Arc;

const N: usize = 12;
const PROBE: [usize; 3] = [0, 5, 6];

fn grid() -> Grid {
    Grid::new(N, N, N, 1e-3, 1e-3, 1e-3).unwrap()
}

fn config(boundary: BoundaryConfig) -> PSTDConfig {
    let mut mask = Array3::from_elem([N; 3], false);
    mask[PROBE] = true;
    mask[[8, 5, 6]] = true;
    PSTDConfig {
        boundary,
        nt: 6,
        sensor_mask: Some(mask),
        ..Default::default()
    }
}

fn cpml() -> BoundaryConfig {
    BoundaryConfig::CPML(CPMLConfig::with_thickness(3).with_alpha(3.0))
}

fn pulse(mode: SourceMode) -> GridSource {
    let mut mask = Array3::zeros([N; 3]);
    mask[PROBE] = 1.0;
    GridSource {
        p_mask: Some(mask),
        p_signal: Some(Array2::from_shape_vec([1, 3], vec![2.0, 0.0, -1.0]).unwrap()),
        p_mode: mode,
        ..Default::default()
    }
}

fn ivp() -> GridSource {
    let mut p = Array3::zeros([N; 3]);
    p[PROBE] = 12.0;
    GridSource {
        p0: Some(p),
        ..Default::default()
    }
}

fn layered(config: PSTDConfig, source: GridSource) -> PSTDSolver {
    let mut medium = HeterogeneousMedium::new_acoustic_only(N, N, N, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    for j in 0..N {
        for k in 0..N {
            medium.sound_speed[[2, j, k]] = 2400.0;
            medium.density[[2, j, k]] = 1850.0;
        }
    }
    PSTDSolver::new(config, grid(), &medium, source).unwrap()
}

fn same(a: &PSTDSolver, b: &PSTDSolver) {
    assert_eq!(a.time_step_index, b.time_step_index);
    assert_eq!(a.config.nt, b.config.nt);
    assert_eq!(a.sensor_indices(), b.sensor_indices());
    assert_eq!(
        a.sensor_recorder.recorded_sample_count(),
        b.sensor_recorder.recorded_sample_count()
    );
    assert_eq!(a.extract_pressure_data(), b.extract_pressure_data());
    assert_eq!(a.fields.p, b.fields.p);
    assert_eq!(a.fields.ux, b.fields.ux);
    assert_eq!(a.fields.uy, b.fields.uy);
    assert_eq!(a.fields.uz, b.fields.uz);
    assert_eq!(a.rhox, b.rhox);
    assert_eq!(a.rhoy, b.rhoy);
    assert_eq!(a.rhoz, b.rhoz);
    assert!(a.fields.p.iter().all(|x| x.is_finite()));
}

#[test]
fn rejected_targets_preserve_a_running_solver_and_its_continuation() {
    let start = || {
        let mut solver = layered(config(cpml()), pulse(SourceMode::Additive));
        solver.set_dirichlet_pml_bypass_x(vec![0]);
        let point = PointSource::new((0.004, 0.004, 0.004), Arc::new(NullSignal));
        solver.add_source_arc(Arc::new(point)).unwrap();
        solver.step_forward().unwrap();
        solver
    };
    let mut actual = start();
    let mut control = start();
    let bad_mask = GridSource {
        p_mask: Some(Array3::zeros([N; 3])),
        ..pulse(SourceMode::Additive)
    };
    let bad_pressure = GridSource {
        p0: Some(Array3::zeros([1; 3])),
        ..Default::default()
    };
    let bad_velocity = GridSource {
        u0: Some((
            Array3::zeros([N; 3]),
            Array3::zeros([1; 3]),
            Array3::zeros([N; 3]),
        )),
        ..Default::default()
    };
    // Finite input coefficients, but their product overflows during scaling.
    let point = VelocityTonePoint {
        position: PROBE,
        weight: Dimensionless::from_base(100.0),
        amplitude: [Velocity::from_base(f64::MAX); 3],
        phase: [Angle::from_base(0.0); 3],
    };
    let tone = GridVelocityTone::new(&grid(), Frequency::from_base(1e5), 0..3, [point]).unwrap();
    let bad_scale = GridSource {
        u_tone: Some(tone),
        ..Default::default()
    };
    for (source, nt) in [
        (bad_mask.clone(), 6),
        (bad_mask, 9),
        (bad_pressure, 7),
        (bad_velocity, 6),
        (bad_scale, 8),
        (ivp(), usize::MAX),
        (ivp(), usize::MAX - 1),
        (ivp(), isize::MAX as usize / 8),
    ] {
        assert!(actual.reset_for_source(source, nt).is_err());
        same(&actual, &control);
        assert_eq!(actual.dirichlet_pml_bypass_x, [0]);
        assert_eq!(actual.dynamic_sources.len(), 1);
    }
    for _ in 1..6 {
        actual.step_forward().unwrap();
        control.step_forward().unwrap();
        same(&actual, &control);
    }
    actual.reset_for_source(ivp(), 6).unwrap();
    assert!(actual.dynamic_sources.is_empty());
    assert!(actual.temporal_sources.is_empty());
    assert!(actual.source_injection_modes.is_empty());
    same(&actual, &layered(config(cpml()), ivp()));
}

#[test]
fn boundary_and_recorder_restart_at_the_initial_sample() {
    for boundary in [
        cpml(),
        BoundaryConfig::PML(DomainPmlConfig::default().with_thickness(2)),
        BoundaryConfig::None,
    ] {
        let mut cfg = config(boundary);
        let mut solver = layered(cfg.clone(), pulse(SourceMode::Dirichlet));
        solver.set_dirichlet_pml_bypass_x(vec![0, 1]);
        solver
            .sensor_recorder
            .append_pressure_sensors_before_recording(&[(1, 1, 1)], (N, N, N))
            .unwrap();
        for expected in [2.0_f64, 0.0, -1.0] {
            solver.step_forward().unwrap();
            assert_eq!(solver.fields.p[PROBE].to_bits(), expected.to_bits());
        }
        solver.set_alpha_np_m(Array3::from_elem([N; 3], 0.25));
        let props = BubblyMediumProps::air_water(2e-6, 0.3e6);
        let void = Array3::from_elem([N; 3], 1e-3);
        assert!(solver
            .set_residual_gas_absorption(void.view(), 1500.0, 1000.0, &props)
            .unwrap());
        for nt in [6, 6, 9, 3] {
            cfg.nt = nt;
            solver.reset_for_source(ivp(), nt).unwrap();
            let mut fresh = layered(cfg.clone(), ivp());
            assert!(solver.dirichlet_pml_bypass_x.is_empty());
            assert_eq!(solver.pml_bypass_plane_scratch.shape(), [0, N, N]);
            assert!(solver.alpha_np_m().is_none());
            assert!(solver.residual_gas_absorption.is_none());
            assert_eq!(solver.sensor_indices(), &[(0, 5, 6), (8, 5, 6)]);
            assert_eq!(solver.sensor_recorder.recorded_sample_count(), 0);
            assert_eq!(
                solver.extract_pressure_data(),
                Some(Array2::zeros([2, nt + 1]))
            );
            let share = 12.0 / (1500.0 * 1500.0) / 3.0;
            assert!((solver.rhox[PROBE] - share).abs() < 1e-20);
            same(&solver, &fresh);
            for _ in 0..nt {
                solver.run_orchestrated(1).unwrap();
                fresh.run_orchestrated(1).unwrap();
                same(&solver, &fresh);
            }
            let trace = solver.recorded_pressure_view().unwrap();
            assert_eq!(trace.shape(), [2, nt + 1]);
            assert_eq!(trace[[0, 0]].to_bits(), 12.0_f64.to_bits());
        }
    }
}

#[test]
fn second_order_rejects_forcing_and_restarts_the_half_coefficient_step() {
    let grid = grid();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let cfg = PSTDConfig {
        kspace_method: KSpaceMethod::KSpaceSecondOrder,
        ..config(BoundaryConfig::None)
    };
    let make = |source| PSTDSolver::new(cfg.clone(), grid.clone(), &medium, source).unwrap();
    let mut solver = make(ivp());
    solver.run_orchestrated(3).unwrap();
    assert!(matches!(
        solver.reset_for_source(pulse(SourceMode::Additive), 4),
        Err(KwaversError::FeatureNotAvailable(_))
    ));
    let mut control = make(ivp());
    control.run_orchestrated(4).unwrap();
    solver.step_forward().unwrap();
    same(&solver, &control);
    // A spatial constant is a pure DC mode and must remain exactly stationary
    // up to FFT roundoff, independent of the previous localized waveform.
    let dc = GridSource {
        p0: Some(Array3::from_elem([N; 3], 5.0)),
        ..Default::default()
    };
    let mut fresh = make(dc.clone());
    solver.reset_for_source(dc, cfg.nt).unwrap();
    for _ in 0..cfg.nt {
        solver.step_forward().unwrap();
        fresh.step_forward().unwrap();
        same(&solver, &fresh);
        assert!(solver.fields.p.iter().all(|p| (p - 5.0).abs() < 1e-12));
    }
}

#[test]
fn cpml_history_and_edge_damping_are_independent_of_the_previous_target() {
    use kwavers_boundary::CPMLBoundary;

    fn memory_response(solver: &mut PSTDSolver, seed: bool) {
        let layer = solver
            .boundary
            .as_mut()
            .unwrap()
            .as_any_mut()
            .downcast_mut::<CPMLBoundary>()
            .unwrap();
        for axis in 0..3 {
            for pressure in [true, false] {
                let mut field = Array3::zeros([N; 3]);
                let mut apply = |gradient: &mut Array3<f64>| {
                    if pressure {
                        layer.update_and_apply_p_gradient_correction(gradient, axis);
                    } else {
                        layer.update_and_apply_v_gradient_correction(gradient, axis);
                    }
                };
                if seed {
                    field.fill(1.0);
                    apply(&mut field);
                    field.fill(0.0);
                }
                apply(&mut field);
                assert_eq!(field.iter().any(|v| v.abs() > 0.0), seed);
            }
        }
    }

    // The fused PSTD path uses split damping. Exercise the boundary's own
    // six convolution histories explicitly so the test detects a missing reset.
    let mut solver = layered(config(cpml()), GridSource::default());
    memory_response(&mut solver, true);
    solver.set_dirichlet_pml_bypass_x(vec![0]);
    solver.rhox.fill(1.0);
    solver.apply_pml_to_density().unwrap();
    assert_eq!(solver.rhox[PROBE].to_bits(), 1.0_f64.to_bits());
    solver.reset_for_source(GridSource::default(), 6).unwrap();
    memory_response(&mut solver, false);
    solver.rhox.fill(1.0);
    solver.apply_pml_to_density().unwrap();
    let outer = (-0.5_f64 * 3.0 * 2400.0 / 1e-3 * 1e-7).exp();
    assert!((solver.rhox[PROBE] - outer).abs() < 1e-14);
    assert_eq!(solver.rhox[[6, 5, 6]].to_bits(), 1.0_f64.to_bits());
}

#[test]
fn velocity_scaling_uses_the_new_mask_and_explicit_ivp_velocity_wins() {
    let cfg = config(BoundaryConfig::None);
    let mut solver = layered(cfg.clone(), ivp());
    solver.run_orchestrated(2).unwrap();
    let mut mask = Array3::zeros([N; 3]);
    mask[PROBE] = 1.0;
    mask[[2, 5, 6]] = -0.5;
    let source = GridSource {
        u_mask: Some(mask),
        u_mode: SourceMode::AdditiveNoCorrection,
        u_signal: Some(Array3::from_vec([3, 1, 1], vec![1.0, 0.0, 0.0]).unwrap()),
        ..Default::default()
    };
    solver.reset_for_source(source.clone(), 6).unwrap();
    let mut fresh = layered(cfg.clone(), source);
    for step in 0..6 {
        solver.step_forward().unwrap();
        fresh.step_forward().unwrap();
        same(&solver, &fresh);
        if step == 0 {
            // 2 c dt / dx, weighted separately on each side of the interface.
            assert!((solver.fields.ux[PROBE] - 0.30).abs() < 1e-14);
            assert!((solver.fields.ux[[2, 5, 6]] + 0.24).abs() < 1e-14);
        }
    }
    let explicit = GridSource {
        u0: Some((
            Array3::from_elem([N; 3], 0.25),
            Array3::zeros([N; 3]),
            Array3::zeros([N; 3]),
        )),
        ..ivp()
    };
    solver.reset_for_source(explicit.clone(), 6).unwrap();
    same(&solver, &layered(cfg, explicit));
    assert!(solver
        .fields
        .ux
        .iter()
        .all(|v| v.to_bits() == 0.25_f64.to_bits()));
    assert!(solver.fields.uy.iter().all(|v| v.abs() < f64::EPSILON));
    assert!(solver.fields.uz.iter().all(|v| v.abs() < f64::EPSILON));
}

#[test]
fn quiescent_additive_samples_skip_injection_but_dirichlet_zero_overrides() {
    use crate::fdtd::SourceHandler;

    let grid = grid();
    let speed = Array3::from_elem([N; 3], 1500.0);
    for mode in [
        SourceMode::Additive,
        SourceMode::AdditiveNoCorrection,
        SourceMode::Dirichlet,
    ] {
        let mut handler = SourceHandler::new(pulse(mode), &grid).unwrap();
        handler.prepare_pressure_source_scaling(&grid, &speed, 1e-7);
        let mut dest = Array3::from_elem([N; 3], 1.0);
        let override_zero = mode == SourceMode::Dirichlet;
        assert_eq!(
            handler.add_pressure_source_into_density(1, &mut dest),
            override_zero
        );
        let expected = if override_zero { 0.0_f64 } else { 1.0_f64 };
        assert_eq!(dest[PROBE].to_bits(), expected.to_bits());
        assert!(handler.add_pressure_source_into_density(2, &mut dest));
        let last = dest[PROBE];
        assert!(last < expected);
        assert!(!handler.add_pressure_source_into_density(3, &mut dest));
        assert_eq!(dest[PROBE].to_bits(), last.to_bits());
    }
}
