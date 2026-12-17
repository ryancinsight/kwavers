//! Time-step orchestration regressions shared by FDTD temporal schemes.

use crate::forward::fdtd::config::{FdtdConfig, TemporalScheme};
use crate::forward::fdtd::solver::FdtdSolver;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::{GridSource, SourceMode};
use leto::Array3;

#[test]
fn every_temporal_scheme_injects_each_velocity_source_once() {
    const N: usize = 6;
    const DX: f64 = 1.0e-3;
    const C0: f64 = 1_500.0;
    const RHO0: f64 = 1_000.0;
    const CFL: f64 = 0.1;
    const AMPLITUDE: f64 = 0.75;
    const SOURCE_CELL: [usize; 3] = [N / 2; 3];

    for scheme in [TemporalScheme::Leapfrog, TemporalScheme::Yoshida4] {
        let grid = Grid::new(N, N, N, DX, DX, DX).expect("test grid must be valid");
        let medium = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, &grid);
        let dt = CFL * DX / C0;

        let mut velocity_mask = Array3::zeros([N, N, N]);
        velocity_mask[SOURCE_CELL] = 1.0;
        let mut velocity_signal = Array3::zeros([3, 1, 1]);
        velocity_signal[[0, 0, 0]] = AMPLITUDE;
        let source = GridSource {
            u_mask: Some(velocity_mask),
            u_signal: Some(velocity_signal),
            u_mode: SourceMode::AdditiveNoCorrection,
            ..GridSource::new_empty()
        };
        let config = FdtdConfig {
            temporal_scheme: scheme,
            staggered_grid: true,
            spatial_order: 2,
            cfl_factor: CFL,
            dt,
            nt: 2,
            ..FdtdConfig::default()
        };
        let mut solver = FdtdSolver::new(config, &grid, &medium, source)
            .expect("velocity-source solver must be valid");

        solver.step_forward().expect("one stable step must succeed");

        // Additive-no-correction injection is 2*c*dt/dx times the supplied
        // signal. Eight roundings bound the scale, multiplication, and sum.
        let expected = 2.0 * C0 * dt / DX * AMPLITUDE;
        let error_bound = 8.0 * f64::EPSILON * expected.abs().max(1.0);
        let observed = solver.fields.ux[SOURCE_CELL];
        let total: f64 = solver.fields.ux.iter().sum();
        assert!(
            (observed - expected).abs() <= error_bound,
            "{scheme:?}: source cell {observed:.17e} differs from one injection {expected:.17e}"
        );
        assert!(
            (total - expected).abs() <= error_bound,
            "{scheme:?}: x-velocity total {total:.17e} differs from one injection {expected:.17e}"
        );
        assert!(
            solver.fields.uy.iter().all(|&value| value == 0.0)
                && solver.fields.uz.iter().all(|&value| value == 0.0),
            "{scheme:?}: an x-directed source changed another velocity component"
        );
    }
}

/// Without a CPML the staggered velocity update fuses each gradient into
/// its component's update; the velocities are the separate sweep and
/// pointwise pass's to the bit, for every stencil order the solver offers.
#[test]
fn the_fused_velocity_update_is_the_sweep_then_the_pass_to_the_bit() {
    for order in [2, 4, 6] {
        let mut solver = super::make_solver(9, 1.0e-4, 1500.0, 1000.0, 0.5, order);
        assert!(
            solver.cpml_boundary.is_none(),
            "the fused route needs no CPML"
        );
        let [nx, ny, nz] = solver.fields.p.shape();
        solver.fields.p = Array3::from_shape_fn((nx, ny, nz), |[i, j, k]| {
            ((i * 7 + j * 3 + k * 5) as f64 * 0.031).sin()
        });
        solver.fields.ux = Array3::from_shape_fn((nx, ny, nz), |[i, j, k]| {
            ((i * 2 + j * 11 + k) as f64 * 0.017).cos()
        });
        let dt = solver.config.dt;
        let expected = [
            (
                leto_ops::Axis::X,
                &solver.fields.ux,
                solver.staggered_density.face(&solver.materials.rho0, 0),
            ),
            (
                leto_ops::Axis::Y,
                &solver.fields.uy,
                solver.staggered_density.face(&solver.materials.rho0, 1),
            ),
            (
                leto_ops::Axis::Z,
                &solver.fields.uz,
                solver.staggered_density.face(&solver.materials.rho0, 2),
            ),
        ]
        .map(|(axis, velocity, density)| {
            let mut gradient = Array3::zeros((nx, ny, nz));
            solver
                .leapfrog_operator
                .gradient_into(axis, solver.fields.p.view(), &mut gradient.view_mut())
                .expect("grid-shaped fields");
            Array3::from_shape_fn((nx, ny, nz), |at| {
                let rho = density[at];
                if rho > 1e-9 {
                    velocity[at] - dt / rho * gradient[at]
                } else {
                    velocity[at]
                }
            })
        });
        solver.update_velocity(dt).expect("velocity update");
        for (component, want, got) in [
            ("ux", &expected[0], &solver.fields.ux),
            ("uy", &expected[1], &solver.fields.uy),
            ("uz", &expected[2], &solver.fields.uz),
        ] {
            for (index, (a, b)) in want.iter().zip(got.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "order {order}: {component} at flat {index}: {a} against {b}"
                );
            }
        }
    }
}

/// Lossless, Cartesian and without a CPML, the staggered pressure update
/// fuses its three divergences into one pass; the pressure is the separate
/// sweeps and update's to the bit, for every stencil order the solver
/// offers.
#[test]
fn the_fused_pressure_update_is_the_sweeps_then_the_update_to_the_bit() {
    for order in [2, 4, 6] {
        let mut solver = super::make_solver(9, 1.0e-4, 1500.0, 1000.0, 0.5, order);
        assert!(solver.cpml_boundary.is_none() && solver.absorption.is_none());
        let shape = solver.fields.p.shape();
        let seeded = |a: usize, b: usize, c: usize, scale: f64| {
            Array3::from_shape_fn(shape, |[i, j, k]| {
                ((i * a + j * b + k * c) as f64 * scale).sin()
            })
        };
        solver.fields.ux = seeded(7, 3, 5, 0.031);
        solver.fields.uy = seeded(2, 11, 1, 0.017);
        solver.fields.uz = seeded(5, 1, 13, 0.023);
        solver.fields.p = seeded(3, 5, 7, 0.041);
        let dt = solver.config.dt;
        let swept = [
            (leto_ops::Axis::X, &solver.fields.ux),
            (leto_ops::Axis::Y, &solver.fields.uy),
            (leto_ops::Axis::Z, &solver.fields.uz),
        ]
        .map(|(axis, component)| {
            let mut divergence = Array3::zeros(shape);
            solver
                .leapfrog_operator
                .divergence_into(axis, component.view(), &mut divergence.view_mut())
                .expect("grid-shaped fields");
            divergence
        });
        let expected = Array3::from_shape_fn(shape, |at| {
            let [dx, dy, dz] = swept.each_ref().map(|d| d[at]);
            solver.fields.p[at] - dt * solver.rho_c_squared[at] * (dz + (dx + dy))
        });
        solver.update_pressure(dt).expect("pressure update");
        for (index, (a, b)) in expected.iter().zip(solver.fields.p.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "order {order}: p at flat {index}: {a} against {b}"
            );
        }
    }
}

#[test]
fn additive_pressure_injection_matches_split_density_for_point_line_and_plane_masks() {
    use crate::forward::pstd::config::BoundaryConfig;
    use crate::forward::pstd::{PSTDConfig, PSTDSolver};
    use leto::Array2;

    const N: usize = 6;
    const DX: f64 = 1e-3;
    const C0: f64 = 1500.0;
    const CFL: f64 = 0.1;
    const AMPLITUDE: f64 = 0.75;
    let dt = CFL * DX / C0;
    let expected = 2.0 * C0 * dt * AMPLITUDE / DX;

    for (nz, width, height) in [
        (1, 1, 1),
        (1, N, 1),
        (N, 1, 1),
        (N, 2, 1),
        (N, N, 1),
        (N, N, N),
    ] {
        let grid = Grid::new(N, N, nz, DX, DX, DX).unwrap();
        let medium = HomogeneousMedium::new(1000.0, C0, 0.0, 0.0, &grid);
        let mask = Array3::from_shape_fn([N, N, nz], |[x, y, z]| {
            if x < width && y < height && z == nz / 2 {
                1.0
            } else {
                0.0
            }
        });
        let source = GridSource {
            p_mask: Some(mask.clone()),
            p_signal: Some(Array2::from_elem([1, 1], AMPLITUDE)),
            p_mode: SourceMode::AdditiveNoCorrection,
            ..GridSource::new_empty()
        };
        let fdtd_config = FdtdConfig {
            spatial_order: 2,
            cfl_factor: CFL,
            dt,
            nt: 1,
            ..FdtdConfig::default()
        };
        let pstd_config = PSTDConfig {
            dt,
            nt: 1,
            boundary: BoundaryConfig::None,
            smooth_sources: false,
            ..PSTDConfig::default()
        };
        let mut fdtd = FdtdSolver::new(fdtd_config, &grid, &medium, source.clone()).unwrap();
        let mut pstd = PSTDSolver::new(pstd_config, grid, &medium, source).unwrap();
        fdtd.step_forward().unwrap();
        pstd.step_forward().unwrap();

        for (index, &weight) in mask.indexed_iter() {
            let (fd_pressure, ps_pressure) = (fdtd.fields.p[index], pstd.pressure_field()[index]);
            let target = weight * expected;
            assert!(
                (ps_pressure - target).abs() < 1e-12,
                "split-density pressure {ps_pressure} != {target}"
            );
            assert!(
                (fd_pressure - target).abs() < 1e-12,
                "FDTD pressure {fd_pressure} != {target} on grid depth {nz} and mask {width}×{height}",
            );
        }
    }
}

#[test]
fn coordinate_keyed_tone_matches_two_step_staggered_pressure_oracle() {
    use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
    use kwavers_source::{GridVelocityTone, VelocityTonePoint};
    use std::f64::consts::FRAC_PI_2;

    let grid = Grid::new(8, 7, 7, 0.001, 0.002, 0.0005).unwrap();
    let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    medium.set_acoustic_properties(0.0, 1.0, 0.0).unwrap();
    let dt = 2e-8;
    let a = [4, 2, 1];
    let b = [1, 2, 4];
    let point = |position, weight, amplitude: [f64; 3], phase| VelocityTonePoint {
        position,
        weight: Dimensionless::from_base(weight),
        amplitude: amplitude.map(Velocity::from_base),
        phase: [Angle::from_base(phase); 3],
    };
    let excitation = GridVelocityTone::new(
        &grid,
        Frequency::from_base(5e6),
        0..2,
        [
            point(b, 0.25, [0.0, 2.0, 0.0], -FRAC_PI_2),
            point(a, -0.5, [0.75, 0.0, 0.25], FRAC_PI_2),
        ],
    )
    .unwrap();
    assert_eq!(
        excitation.points().collect::<Vec<_>>(),
        [(4, 2, 1, -0.5), (1, 2, 4, 0.25)]
    );
    let config = FdtdConfig {
        temporal_scheme: TemporalScheme::Leapfrog,
        staggered_grid: true,
        spatial_order: 2,
        cfl_factor: 0.1,
        dt,
        nt: 2,
        ..FdtdConfig::default()
    };
    let source = GridSource {
        u_tone: Some(excitation),
        u_mode: SourceMode::AdditiveNoCorrection,
        ..GridSource::new_empty()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, source).unwrap();
    let indices = [a, [5, 2, 1], [4, 2, 2], b, [1, 3, 4], [4, 3, 1], [4, 2, 3]];
    // Independent scalar stencil: forward gradient for u, backward
    // divergence for p, with 2*c*dt/dx_axis times signed raw drive.
    let reference = [
        [2362.5, -1012.5, -1350.0, 337.5, -337.5, 0.0, 0.0],
        [
            6_608.205_774_210_813,
            -2_832.435_331_804_634,
            -3_770.910_442_406_179,
            944.777_923_101_544_7,
            -944.777_923_101_544_7,
            0.5315625,
            -4.86,
        ],
    ];
    for (step, expected) in reference.into_iter().enumerate() {
        solver.step_forward().unwrap();
        for (pos, truth) in indices.into_iter().zip(expected) {
            let actual = solver.fields.p[pos];
            assert!(
                (actual - truth).abs() <= 1e-8,
                "step {step} {pos:?}: {actual} != {truth}"
            );
        }
    }
    // An already prepared scale must never be applied with a different
    // phase clock, and rejection must leave the wavefield untouched.
    let before = solver.fields.p.clone();
    solver.config.dt *= 0.5;
    let error = solver
        .step_forward()
        .expect_err("mutating the prepared tone clock is unsupported");
    assert!(error.to_string().contains("cannot change timestep"));
    assert_eq!(solver.fields.p, before);
}

#[test]
fn velocity_tone_refuses_overflowing_finite_coefficients_before_propagation() {
    use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
    use kwavers_source::{GridVelocityTone, VelocityTonePoint};
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let dt = 1e-7;
    let tone = GridVelocityTone::new(
        &grid,
        Frequency::from_base(2.5e6),
        0..2,
        [VelocityTonePoint {
            position: [4, 4, 4],
            weight: Dimensionless::from_base(10.0),
            amplitude: [f64::MAX, 0.0, 0.0].map(Velocity::from_base),
            phase: [Angle::from_base(0.0); 3],
        }],
    )
    .unwrap();
    let source = GridSource {
        u_tone: Some(tone),
        u_mode: SourceMode::AdditiveNoCorrection,
        ..GridSource::new_empty()
    };
    let config = FdtdConfig {
        dt,
        nt: 2,
        cfl_factor: 0.2,
        ..FdtdConfig::default()
    };
    let Err(error) = FdtdSolver::new(config, &grid, &medium, source) else {
        panic!("3 × f64::MAX cannot be injected");
    };
    assert!(error
        .to_string()
        .contains("scaled velocity tone cannot be represented"));
}
