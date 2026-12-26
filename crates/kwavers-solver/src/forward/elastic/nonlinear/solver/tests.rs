use super::super::config::NonlinearSWEConfig;
use super::super::material::HyperelasticModel;
use super::NonlinearElasticWaveSolver;
use kwavers_core::constants::acoustic_parameters::{DB_TO_NP, WATER_ABSORPTION_ALPHA_0};
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use leto::Array3;

/// CFL stability factor used internally by [`NonlinearElasticWaveSolver::calculate_time_step_for_amplitude`].
const CFL: f64 = 0.225;
/// Reference displacement scale used in the nonlinear CFL formula \[m\].
const U_REF: f64 = 1e-3;

/// Verify construction invariants for `NonlinearElasticWaveSolver`.
///
/// ## Invariants (contractual at construction)
///
/// 1. Grid dimensions are preserved from the input `Grid`.
/// 2. Attenuation coefficient ≥ 0 (physical requirement: absorption is non-negative).
/// 3. Configuration parameters are stored without modification.
///
/// These invariants are required by all subsequent time-stepping calls.
#[test]
fn test_nonlinear_solver_creation() {
    let nx = 16_usize;
    let ny = 16_usize;
    let nz = 16_usize;
    let dx = 0.001_f64;
    let grid = Grid::new(nx, ny, nz, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let beta = 0.1_f64;
    let config = NonlinearSWEConfig {
        nonlinearity_parameter: beta,
        ..Default::default()
    };

    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();

    // Invariant 1: grid dimensions match input.
    assert_eq!(solver.grid.nx, nx, "grid.nx must equal {nx}");
    assert_eq!(solver.grid.ny, ny, "grid.ny must equal {ny}");
    assert_eq!(solver.grid.nz, nz, "grid.nz must equal {nz}");

    // Invariant 2: attenuation is non-negative.
    assert!(
        solver.attenuation_np_per_m >= 0.0,
        "attenuation_np_per_m must be >= 0, got {}",
        solver.attenuation_np_per_m
    );

    // KW-SWE-OPTICAL-ATTENUATION: the seed is the ACOUSTIC absorption at the
    // reference frequency, not the optical μa constructor argument (0.5/m).
    // The medium carries the water power law, so attenuation must be
    // α(1 MHz) = 0.02533 Np/m (Szabo 1994).
    let expected = WATER_ABSORPTION_ALPHA_0 * DB_TO_NP * 100.0;
    assert!(
        (solver.attenuation_np_per_m - expected).abs() <= 1e-12 * expected,
        "attenuation must be acoustic α(1 MHz) = {expected} Np/m, got {}",
        solver.attenuation_np_per_m
    );

    // Invariant 3: nonlinearity_parameter preserved.
    assert_eq!(
        solver.config.nonlinearity_parameter, beta,
        "config.nonlinearity_parameter must be {beta}"
    );
}

/// CFL condition for nonlinear elastic waves (LeVeque 2002, §11.1):
///
/// `dt = CFL · Δx / c_max`  where  `c_max = c₀ · (1 + β · |u| / u_ref)`
///
/// With default config (β=0.1, max_strain=1.0, Δx=1 mm, no `max_dt`):
/// - `max_abs_u = 1.0 × 10⁻³ m = u_ref` → `max_u_over_ref = 1.0`
/// - `c₀ = √(μ/ρ)`, the shear speed, and `c_max = 1.1 c₀`
/// - `dt = 0.225 × 0.001 / c_max`
#[test]
fn cfl_time_step_matches_analytical_formula() {
    let grid = Grid::new(16, 16, 16, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let config = NonlinearSWEConfig::default();

    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();
    let dt = solver.calculate_time_step();

    let c0 = solver.shear_wave_speed;
    const BETA: f64 = 0.1; // default nonlinearity_parameter
    const MAX_STRAIN: f64 = 1.0; // default max_strain
    const DX: f64 = 0.001; // grid spacing [m]

    let max_abs_u = MAX_STRAIN * U_REF; // = 1e-3
    let max_u_over_ref = max_abs_u / U_REF; // = 1.0
    let c_max = c0 * BETA.mul_add(max_u_over_ref, 1.0);
    let expected = CFL * DX / c_max;

    assert!(
        (dt - expected).abs() < 1e-20,
        "CFL time step mismatch: expected={:.10e} s, computed={:.10e} s",
        expected,
        dt
    );
}

/// When Δx is large, `dt_cfl = CFL·Δx/c_max > max_dt`, so the cap enforces `dt = max_dt`.
///
/// With Δx = 0.1 m and `c_max ≈ 1.55 m/s`, `dt_cfl ≈ 1.4 × 10⁻² s`, so a cap of
/// 0.9 µs sets the step.
#[test]
fn cfl_time_step_capped_by_max_dt_for_coarse_grid() {
    let dx_coarse = 0.1_f64; // 100 mm → dt_cfl >> max_dt
    let grid = Grid::new(16, 16, 16, dx_coarse, dx_coarse, dx_coarse).unwrap();
    let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let config = NonlinearSWEConfig {
        max_dt: 9.0e-7,
        ..Default::default()
    };

    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();
    let dt = solver.calculate_time_step();

    let expected = 9.0e-7_f64;
    assert!(
        (dt - expected).abs() < 1e-20,
        "max_dt cap not applied: expected={:.6e}, computed={:.6e}",
        expected,
        dt
    );
}

/// Verify the monotone time ordering invariant of `propagate_waves`.
///
/// `history[0].time == 0` (initial snapshot before any stepping).
/// For all i ≥ 1, `history`i`.time > history[i-1].time`
/// (each saved frame advances simulation time by at least one step).
/// `history.last().time > 0` (propagation advanced past t=0).
#[test]
fn wave_propagation_history_is_monotone_in_time() {
    let grid = Grid::new(16, 8, 8, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let config = NonlinearSWEConfig {
        nonlinearity_parameter: 0.05,
        enable_harmonics: false,
        ..Default::default()
    };

    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();
    let mut initial = Array3::zeros((16, 8, 8));
    initial[[8, 4, 4]] = 1e-6;

    let history = solver.propagate_waves(&initial).unwrap();

    assert!(
        (history.len()) >= 2,
        "history must contain at least initial + final frame; got {}",
        (history.len())
    );

    assert_eq!(
        history[0].time, 0.0,
        "initial history frame must be at t=0; got {:.6e}",
        history[0].time
    );

    for i in 1..(history.len()) {
        assert!(
            history[i].time > history[i - 1].time,
            "history time not strictly monotone at index {}: {:.6e} ≤ {:.6e}",
            i,
            history[i].time,
            history[i - 1].time
        );
    }

    assert!(
        history.last().unwrap().time > 0.0,
        "final time must be > 0; got {:.6e}",
        history.last().unwrap().time
    );
}

/// Verify the final simulation time matches the expected integration duration.
///
/// For Δx = 1 mm, NX = 16, β = 0.05, max_dt = 1e-4 s, initial amplitude = 1e-6 m
/// and the shear speed c₀ ≈ 1.4 m/s, the run crosses the domain once,
/// `domain_time = NX · Δx / c₀ ≈ 11 ms`, in steps of
/// `dt = min(CFL·Δx/c_max, max_dt) = max_dt`.
///
/// `n_steps = steps_covering(simulation_time, dt)` ≥ 2, and the step is shortened
/// to end on `simulation_time`. We verify `final_time ≈ domain_time` to within
/// one step tolerance.
#[test]
fn wave_propagation_final_time_matches_domain_crossing_time() {
    let nx = 16_usize;
    let dx = 0.001_f64;
    let grid = Grid::new(nx, 8, 8, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let max_dt = 1e-4_f64;
    let beta = 0.05_f64;
    let config = NonlinearSWEConfig {
        nonlinearity_parameter: beta,
        enable_harmonics: false,
        max_dt,
        ..Default::default()
    };

    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();
    let mut initial = Array3::zeros((nx, 8, 8));
    initial[[8, 4, 4]] = 1e-6;

    let history = solver.propagate_waves(&initial).unwrap();
    let final_time = history.last().unwrap().time;

    let c = solver.shear_wave_speed;
    let max_abs_u = 1e-6_f64;
    let max_u_over_ref = (max_abs_u / U_REF).max(0.0);
    let c_max = c * beta.mul_add(max_u_over_ref, 1.0);
    let dt_cfl = CFL * dx / c_max.max(f64::EPSILON);
    let dt = dt_cfl.min(max_dt).max(f64::EPSILON);

    let domain_time = (nx as f64 * dx) / c;
    // simulation_time = domain_time.min(frac * t_shock).max(dt)
    // With max_abs_u < 1e-3 and beta = 0.05: frac = 0.30
    // t_shock: gradient at i=7,9 from single point at [8,4,4]:
    //   grad ~ |initial[9,4,4] - initial[7,4,4]| / (2*dx) = 1e-6 / 0.002 = 5e-4
    //   t_shock = u_ref / (c*beta*grad) = 1e-3 / (1.4*0.05*5e-4) ≈ 28 s
    let max_grad = max_abs_u / (2.0 * dx); // central difference across the single nonzero point
    let t_shock = if beta > 0.0 && max_grad > 0.0 {
        (U_REF / (c * beta * max_grad)).max(dt)
    } else {
        f64::INFINITY
    };
    let frac = 0.30; // beta=0.05, max_abs_u < 1e-3
    let simulation_time = domain_time.min(frac * t_shock).max(dt);
    let n_steps = (kwavers_core::time::steps_covering(simulation_time, dt) as usize).max(2);
    let expected_final_time = n_steps as f64 * dt;

    assert!(
        (final_time - expected_final_time).abs() <= dt,
        "final time mismatch: expected≈{:.6e} s, got {:.6e} s (tolerance=dt={:.2e})",
        expected_final_time,
        final_time,
        dt
    );
}

/// A domain-crossing time that is a whole number `K` of steps runs exactly
/// `K` steps. `propagate_waves` counted `ceil(t / dt)`, which is `K + 1` when
/// the quotient rounds a few ulps above `K` (#1291, judge note N5 on #1830);
/// it now uses `kwavers_core::time::steps_covering`.
#[test]
fn a_whole_multiple_crossing_time_takes_exactly_its_step_count() {
    let nx = 16_usize;
    let dx = 0.001_f64;
    let grid = Grid::new(nx, 8, 8, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let rho0 = kwavers_medium::density_at(&medium, 0.0, 0.0, 0.0, &grid).into_base();
    let c = (material.shear_modulus() / rho0).sqrt();
    let domain_time = (nx as f64 * dx) / c;
    // From 80 steps on, `max_dt` is below the CFL step and sets the count. The
    // first step count whose quotient lands above the integer, so a bare
    // `ceil` takes one step too many.
    let (k, max_dt) = (80..400_usize)
        .map(|k| (k, domain_time / k as f64))
        .find(|&(k, dt)| (domain_time / dt).ceil() as usize != k)
        .expect("a step count whose quotient rounds up exists in range");

    let config = NonlinearSWEConfig {
        nonlinearity_parameter: 0.05,
        enable_harmonics: false,
        max_dt,
        ..Default::default()
    };
    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();
    let mut initial = Array3::zeros((nx, 8, 8));
    initial[[8, 4, 4]] = 1e-6;

    let history = solver.propagate_waves(&initial).unwrap();
    let final_time = history.last().unwrap().time;
    assert_eq!(final_time, k as f64 * max_dt, "K = {k}");
}

/// Regression tests for #1433:
/// - `u_second` uses 3-level leapfrog driven by `β u₁ ∇²u₁` (propagates & scales linearly with β).
/// - `u₃` uses `2 ∇u₁·∇u₂` (not `divergence_product`).
/// - `u₄` cascades from `u₃` (`u_harmonics[0]`), not `u₂` (`u_second`).
#[test]
fn harmonics_use_leapfrog_grad_dot_and_correct_cascade_1433() {
    let nx = 12_usize;
    let dx = 1.0e-3_f64;
    let grid = Grid::new(nx, nx, nx, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();

    let dt = 1.0e-5_f64;
    let beta = 2.0_f64;
    let config = NonlinearSWEConfig {
        nonlinearity_parameter: beta,
        enable_harmonics: true,
        n_harmonics: 4,
        ..Default::default()
    };
    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();

    // 1. Free-mode oscillation test for u_second with u_fundamental = 0:
    //    leapfrog must preserve amplitude and oscillate rather than monotonically decay.
    let mut field = super::super::wave_field::NonlinearElasticWaveField::new(nx, nx, nx, 4);
    field.u_second[[6, 6, 6]] = 1.0;
    field.u_second_prev[[6, 6, 6]] = 1.0;
    let c2 = 2000.0 / 1000.0; // μ/ρ for the Neo-Hookean fixture
    let expected_lap = -6.0 / (dx * dx);
    solver.generate_harmonics(&mut field, dt);
    let expected_u2 = 2.0 * 1.0 - 1.0 + dt * dt * c2 * expected_lap;
    assert!(
        (field.u_second[[6, 6, 6]] - expected_u2).abs() < 1e-12,
        "u_second leapfrog mismatch: {} vs {}",
        field.u_second[[6, 6, 6]],
        expected_u2
    );

    // 2. Second-harmonic source uses β · u₁ · ∇²u₁ (zero when u₁ is spatially constant).
    field.reset();
    assert!(field.u_second_prev.iter().all(|&v| v == 0.0));
    assert!(field
        .u_harmonics_prev
        .iter()
        .all(|a| a.iter().all(|&v| v == 0.0)));
    //    The sources read the level the leapfrog is centred on, which the advance
    //    of the lower orders leaves in the `_prev` buffers. The static fields of
    //    parts 2 to 4 are the same at both levels.
    field.u_fundamental.fill(1.0);
    field.u_fundamental_prev.fill(1.0);
    solver.generate_harmonics(&mut field, dt);
    assert!(
        field.u_second.iter().all(|&v| v.abs() < 1e-15),
        "spatially constant u₁ has ∇²u₁=0 so u₂ must remain 0"
    );

    // 3. Third-harmonic source uses 2·∇u₁·∇u₂ (not divergence_product).
    //    With linear fields u₁ = x and u₂ = x, ∇²u₁ = ∇²u₂ = 0 and divergence_product = 0,
    //    while 2·∇u₁·∇u₂ = 2.0 everywhere in the interior.
    field.reset();
    for i in 0..nx {
        let x = i as f64 * dx;
        for j in 0..nx {
            for k in 0..nx {
                field.u_fundamental[[i, j, k]] = x;
                field.u_fundamental_prev[[i, j, k]] = x;
                field.u_second[[i, j, k]] = x;
                field.u_second_prev[[i, j, k]] = x;
            }
        }
    }
    solver.generate_harmonics(&mut field, dt);
    let expected_u3 = dt * dt * beta * 2.0;
    assert!(
        (field.u_harmonics[0][[6, 6, 6]] - expected_u3).abs() < 1e-12,
        "u₃ should be driven by 2·∇u₁·∇u₂: {} vs {}",
        field.u_harmonics[0][[6, 6, 6]],
        expected_u3
    );

    // 4. Fourth harmonic (u_harmonics[1]) cascades from u₃ (u_harmonics[0]), NOT u₂ (u_second).
    field.reset();
    for i in 0..nx {
        let x = i as f64 * dx;
        for j in 0..nx {
            for k in 0..nx {
                field.u_fundamental[[i, j, k]] = 1.0;
                field.u_fundamental_prev[[i, j, k]] = 1.0;
                field.u_second[[i, j, k]] = x * x; // non-zero Laplacian in u₂
                field.u_second_prev[[i, j, k]] = x * x;
            }
        }
    }
    solver.generate_harmonics(&mut field, dt);
    // Because u₃ starts at 0 and u₁=1 has ∇u₁=0, u₃ gets only β·1·∇²u₂ = 2β·dt² (constant),
    // so after swap, ∇²u₃ = 0 at interior point (6,6,6), and u₄ MUST remain 0.
    // The old buggy code read u₂ (∇²u₂ = 2) directly and gave a huge nonzero u₄.
    assert!(
        field.u_harmonics[1][[6, 6, 6]].abs() < 1e-15,
        "u₄ must cascade from u₃ (not u₂): got {}",
        field.u_harmonics[1][[6, 6, 6]]
    );
}

#[test]
fn fundamental_line_matches_the_full_harmonic_march() {
    let run = |width, enable_harmonics| {
        let grid = Grid::new(32, width, width, 0.001, 0.001, 0.001).unwrap();
        let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
        let config = NonlinearSWEConfig {
            max_dt: 0.0001,
            enable_harmonics,
            ..Default::default()
        };
        let solver = NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            config,
        )
        .unwrap();
        let mut initial = Array3::zeros((32, width, width));
        for i in 0..32 {
            initial[[i, width / 2, width / 2]] =
                1e-3 * (std::f64::consts::TAU * i as f64 / 32.0).sin();
        }
        solver.propagate_waves(&initial).unwrap()
    };
    let line = run(1, false);
    let volume = run(5, true);
    assert_eq!(line.len(), volume.len());
    for (a, b) in line.iter().zip(&volume) {
        assert_eq!(a.time, b.time);
        for i in 0..32 {
            assert_eq!(
                a.u_fundamental[[i, 0, 0]].to_bits(),
                b.u_fundamental[[i, 2, 2]].to_bits()
            );
            assert_eq!(
                a.u_fundamental_prev[[i, 0, 0]].to_bits(),
                b.u_fundamental_prev[[i, 2, 2]].to_bits()
            );
        }
        assert!(b.u_harmonics[0].iter().all(|v| v.is_finite()));
    }
    assert!(volume.last().unwrap().u_harmonics[0]
        .iter()
        .any(|&v| v != 0.0));
}

#[test]
fn higher_orders_use_shear_speed_and_respect_transverse_spacing() {
    use super::super::NonlinearElasticWaveField;

    let grid = Grid::new(5, 5, 5, 0.001, 0.0001, 0.0002).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    let config = NonlinearSWEConfig {
        n_harmonics: 4,
        max_dt: 1.0,
        ..Default::default()
    };
    let solver = NonlinearElasticWaveSolver::new(
        &grid,
        &medium,
        HyperelasticModel::neo_hookean_soft_tissue(),
        config,
    )
    .unwrap();
    let dt = solver.calculate_time_step_for_amplitude(0.0);
    let c_sq = 2000.0_f64 / 1000.0;
    assert!((dt * c_sq.sqrt() / grid.dy - CFL).abs() < 1e-14);

    // A unit impulse with zero initial velocity and no fundamental isolates
    // the homogeneous leapfrog stencil for the second through fourth orders.
    let mut field = NonlinearElasticWaveField::new(5, 5, 5, 4);
    field.u_second[[2, 2, 2]] = 1.0;
    field.u_second_prev[[2, 2, 2]] = 1.0;
    for order in 0..2 {
        field.u_harmonics[order][[2, 2, 2]] = 1.0;
        field.u_harmonics_prev[order][[2, 2, 2]] = 1.0;
    }
    solver.generate_harmonics(&mut field, dt);
    let sum = [grid.dx, grid.dy, grid.dz]
        .iter()
        .map(|h| 1.0 / (h * h))
        .sum::<f64>();
    let expected = 1.0 - 2.0 * dt * dt * c_sq * sum;
    assert!((field.u_second[[2, 2, 2]] - expected).abs() < 1e-14);
    for wave in &field.u_harmonics {
        assert!((wave[[2, 2, 2]] - expected).abs() < 1e-14);
    }
}

/// Without a cap the CFL step stays below the 3-D leapfrog limit
/// `c·Δt·√(1/Δx² + 1/Δy² + 1/Δz²) = 1`, also where `Δy` or `Δz` is finer than
/// `Δx`, and the harmonics stay bounded over a domain crossing.
#[test]
fn uncapped_step_is_stable_on_anisotropic_grids() {
    for [dx, dy, dz] in [
        [1e-3_f64, 1e-3, 1e-3],
        [1e-3, 0.4e-3, 0.4e-3],
        [1e-3, 2e-3, 0.25e-3],
        [0.5e-3, 1e-3, 1e-3],
    ] {
        let grid = Grid::new(16, 16, 16, dx, dy, dz).unwrap();
        let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
        let solver = NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            NonlinearSWEConfig {
                n_harmonics: 4,
                ..Default::default()
            },
        )
        .unwrap();

        let source = 1e-6;
        let dt = solver.calculate_time_step_for_amplitude(source);
        let courant =
            solver.shear_wave_speed * dt * (dx.powi(-2) + dy.powi(-2) + dz.powi(-2)).sqrt();
        assert!(
            courant < 1.0,
            "[{dx}, {dy}, {dz}]: Courant number {courant}"
        );

        let mut initial = Array3::zeros((16, 16, 16));
        initial[[8, 8, 8]] = source;
        let history = solver.propagate_waves(&initial).unwrap();
        let last = history.last().unwrap();
        for order in 1..=4 {
            // `all` also rejects NaN, which a `max` fold would skip.
            assert!(
                last.get_harmonic(order).iter().all(|u| u.abs() <= source),
                "[{dx}, {dy}, {dz}]: u{order} must stay below the source"
            );
        }
    }
}

/// The step also respects the artificial dissipation `ν = coefficient · c`,
/// which is explicit: `Δt ≤ Δx²/(2ν)`. The wave then never exceeds its initial
/// peak. At the CFL step alone, `νΔt/Δx²` would be 2.25 and 22.5 here and
/// the march would diverge.
#[test]
fn dissipation_limits_the_step_and_raises_no_extremum() {
    let dx = 1e-3_f64;
    let grid = Grid::new(32, 3, 3, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    let amplitude = 1e-6;
    let initial = Array3::from_shape_fn((32, 3, 3), |[i, _, _]| {
        amplitude * (std::f64::consts::TAU * i as f64 / 16.0).sin()
    });
    for dissipation_coeff in [0.01, 0.1] {
        let solver = NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            NonlinearSWEConfig {
                dissipation_coeff,
                ..Default::default()
            },
        )
        .unwrap();
        let dt = solver.calculate_time_step_for_amplitude(amplitude);
        let expected = 0.5 * dx * dx / (dissipation_coeff * 2.0_f64.sqrt());
        assert!((dt / expected - 1.0).abs() < 1e-12, "dt = {dt:e}");

        for field in solver.propagate_waves(&initial).unwrap() {
            assert!(field
                .u_fundamental
                .iter()
                .all(|u| u.abs() <= amplitude * (1.0 + 1e-12)));
        }
    }
}

/// Relative L₂ error of the second harmonic on `32r × (7r+1)²` cells of `1/r` mm,
/// over every node of every saved frame of one transit.
///
/// The fundamental `u₁ = A sin(k(x − ct)) w(y) w(z)` with `w = sin²(πy/W)` has
/// two periods of 16 mm. `u₂` is zero at `t = 0` and on the faces of the box,
/// so each mode `sin(lπx/X) sin(mπy/W) sin(nπz/W)` of
/// `∂²u₂/∂t² = c²∇²u₂ + βu₁∇²u₁` is an oscillator,
///
/// `q'' + Ω²q = ½βA²G (1ₗ − Cₗ cos ωt − Sₗ sin ωt)`, `ω = 2ck`,
/// `Ω² = c²((lπ/X)² + (mπ/W)² + (nπ/W)²)`,
///
/// where `1ₗ`, `Cₗ`, `Sₗ` and `G` are the sine coefficients of `1`, `cos 2kx`,
/// `sin 2kx` and the transverse factor `−k²w²w² + ww''w² + w²ww''`. The closed
/// form was checked against SciPy's DOP853 mode by mode (relative difference
/// below 1e-11).
fn second_harmonic_error(refinement: usize) -> f64 {
    use std::f64::consts::PI;
    const BETA: f64 = 0.1;
    const AMPLITUDE: f64 = 1e-6;
    /// Modes along x, and odd modes along y and along z. The even ones vanish.
    const AXIAL: usize = 60;
    const TRANSVERSE: usize = 8;

    let (nx, n) = (32 * refinement, 7 * refinement + 1);
    let h = 1e-3 / refinement as f64;
    let (k, width, length) = (2.0 * PI / 16e-3, 7e-3, (nx - 1) as f64 * h);
    let window = |j: usize| (PI * j as f64 * h / width).sin().powi(2);
    let initial = Array3::from_shape_fn((nx, n, n), |[i, j, l]| {
        AMPLITUDE * (k * i as f64 * h).sin() * window(j) * window(l)
    });

    let grid = Grid::new(nx, n, n, h, h, h).unwrap();
    let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    medium.set_acoustic_properties(0.0, 2.0, 0.0).unwrap();
    let c = 2.0_f64.sqrt(); // √(μ/ρ) of the Neo-Hookean fixture
    let solver = NonlinearElasticWaveSolver::new(
        &grid,
        &medium,
        HyperelasticModel::neo_hookean_soft_tissue(),
        NonlinearSWEConfig {
            nonlinearity_parameter: BETA,
            n_harmonics: 2,
            ..Default::default()
        },
    )
    .unwrap();

    let p = PI / width;
    let odd = |index: usize| (2 * index + 1) as f64;
    // The coefficient of cos 2qθ on sin mθ over (0, π), for odd m. With
    // θ = πy/W, w² = (3 − 4 cos 2θ + cos 4θ)/8 and
    // ww'' = (π/W)²(cos 2θ − ½ − ½ cos 4θ).
    let cosine = |q: f64, m: f64| 4.0 * m / (PI * (m * m - 4.0 * q * q));
    let squared = |m: f64| (3.0 * cosine(0.0, m) - 4.0 * cosine(1.0, m) + cosine(2.0, m)) / 8.0;
    let curved = |m: f64| p * p * (cosine(1.0, m) - 0.5 * cosine(0.0, m) - 0.5 * cosine(2.0, m));
    let transverse = |m: f64, n: f64| {
        -k * k * squared(m) * squared(n) + squared(m) * curved(n) + curved(m) * squared(n)
    };
    let omega = 2.0 * c * k;
    let amplitude = |mode: usize, m: f64, n: f64, t: f64| {
        let g = mode as f64 * PI / length;
        let (above, below) = (g + 2.0 * k, g - 2.0 * k);
        let one = 2.0 * (1.0 - (g * length).cos()) / (g * length);
        let cosine = ((1.0 - (above * length).cos()) / above
            + (1.0 - (below * length).cos()) / below)
            / length;
        let sine = ((below * length).sin() / below - (above * length).sin() / above) / length;
        let natural = c * (g * g + p * p * (m * m + n * n)).sqrt();
        let detuning = natural * natural - omega * omega;
        let response = one * (1.0 - (natural * t).cos()) / (natural * natural)
            - cosine * ((omega * t).cos() - (natural * t).cos()) / detuning
            - sine * ((omega * t).sin() - omega / natural * (natural * t).sin()) / detuning;
        0.5 * BETA * AMPLITUDE * AMPLITUDE * transverse(m, n) * response
    };

    let across = |mode: usize, j: usize| (odd(mode) * p * j as f64 * h).sin();
    let (mut error, mut norm) = (0.0, 0.0);
    for field in &solver.propagate_waves(&initial).unwrap()[1..] {
        let modes = Array3::from_shape_fn((AXIAL, TRANSVERSE, TRANSVERSE), |[l, m, n]| {
            amplitude(l + 1, odd(m), odd(n), field.time)
        });
        for i in 0..nx {
            // Sum the modes along x, then along y, then along z.
            let mut plane = [[0.0; TRANSVERSE]; TRANSVERSE];
            for ([l, m, n], q) in modes.indexed_iter() {
                plane[m][n] += q * ((l + 1) as f64 * PI * i as f64 * h / length).sin();
            }
            for j in 0..n {
                let mut line = [0.0; TRANSVERSE];
                for (m, row) in plane.iter().enumerate() {
                    for (sum, value) in line.iter_mut().zip(row) {
                        *sum += value * across(m, j);
                    }
                }
                for l in 0..n {
                    let exact: f64 = (0..TRANSVERSE).map(|n| line[n] * across(n, l)).sum();
                    error += (field.u_second[[i, j, l]] - exact).powi(2);
                    norm += exact * exact;
                }
            }
        }
    }
    (error / norm).sqrt()
}

/// The second harmonic converges to the solution of its forced wave equation at
/// the default step. With 16, 32 and 48 cells per wavelength an independent
/// NumPy evaluation of the closed form gives 34.3, 18.1 and 12.0 %. The limiter of
/// the fundamental, which clips its crests, holds the rate near first order.
#[test]
fn second_harmonic_converges_to_the_forced_wave_solution() {
    let errors = [1, 2, 3].map(second_harmonic_error);
    eprintln!("second-harmonic error by grid: {errors:?}");
    assert!(errors[0] < 0.35 && errors[1] < 0.19 && errors[2] < 0.125);
    assert!((errors[0] / errors[2]).ln() / 3.0_f64.ln() > 0.9);
}

/// The harmonics are second order in time.
///
/// `(uⁿ⁺¹ − 2uⁿ + uⁿ⁻¹)/Δt² = ∂²u/∂t²(tₙ) + O(Δt²)`, so a source at `tₙ` gives a
/// global error `O(Δt²)`, and one at `tₙ₊₁` adds `Δt ∂s/∂t`. The start needs
/// `u(−Δt) = ½Δt² s(0)`; zero in its place adds an initial velocity `½Δt s(0)`.
/// Either mistake alone leaves the scheme first order.
///
/// The fundamental is the exact travelling wave here, so its limiter does not
/// hide the order. The grid is fixed, and `log₂(|a − b| / |b − c|)` of the
/// fields at one time from `n`, `2n` and `4n` steps is the order. A NumPy march
/// of the same equations gives 2.0, and tends to 1.0 with either mistake.
#[test]
fn harmonics_are_second_order_in_time() {
    use super::super::wave_field::NonlinearElasticWaveField;
    use std::f64::consts::PI;

    let (nx, n, h) = (24_usize, 8_usize, 1e-3_f64);
    let grid = Grid::new(nx, n, n, h, h, h).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    let solver = NonlinearElasticWaveSolver::new(
        &grid,
        &medium,
        HyperelasticModel::neo_hookean_soft_tissue(),
        NonlinearSWEConfig::default(),
    )
    .unwrap();
    let c = solver.shear_wave_speed;
    let window = |j: usize| (PI * j as f64 / (n - 1) as f64).sin().powi(2);
    let fundamental = |t: f64| {
        Array3::from_shape_fn((nx, n, n), |[i, j, l]| {
            1e-6 * (2.0 * PI / 16e-3 * (i as f64 * h - c * t)).sin() * window(j) * window(l)
        })
    };

    // `lead` steps separate the source from the level the leapfrog is centred on.
    let march = |steps: usize, lead: usize, start: bool| {
        let duration = 7.5e-3;
        let dt = duration / steps as f64;
        let mut field = NonlinearElasticWaveField::new(nx, n, n, 4);
        field.u_fundamental = fundamental(0.0);
        if start {
            solver.start_harmonics(&mut field, dt);
        }
        for step in 0..steps {
            field.u_fundamental_prev = fundamental((step + lead) as f64 * dt);
            field.u_fundamental = fundamental((step + 1) as f64 * dt);
            solver.generate_harmonics(&mut field, dt);
        }
        field
    };
    let order_in_time = |harmonic: usize, lead: usize, start: bool| {
        let fields = [48, 96, 192].map(|steps| march(steps, lead, start));
        let distance = |a: usize, b: usize| {
            fields[a]
                .get_harmonic(harmonic)
                .iter()
                .zip(fields[b].get_harmonic(harmonic).iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        (distance(0, 1) / distance(1, 2)).log2()
    };

    for harmonic in 2..=4 {
        let order = order_in_time(harmonic, 0, true);
        eprintln!("u{harmonic}: order {order}");
        assert!((order - 2.0).abs() < 0.1, "u{harmonic}: order {order}");
    }
    // Both mistakes together, as before the source was centred, and the start alone.
    let (former, from_zero) = (order_in_time(2, 1, false), order_in_time(2, 0, false));
    eprintln!("u2: order {former} with a leading source from zero, {from_zero} from zero");
    assert!(former < 1.5 && from_zero < 1.5);
}

/// The default history keeps at most 50 snapshots besides the first and last.
#[test]
fn history_is_bounded_at_the_default_step() {
    for nx in [16_usize, 32, 45, 64] {
        let grid = Grid::new(nx, 3, 3, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
        let solver = NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            NonlinearSWEConfig::default(),
        )
        .unwrap();
        let mut initial = Array3::zeros((nx, 3, 3));
        initial[[nx / 2, 1, 1]] = 1e-6;
        let history = solver.propagate_waves(&initial).unwrap();
        let steps = (nx as f64 / CFL).ceil(); // one crossing
        assert!((history.len() as f64) >= (steps / 2.0).min(25.0));
        assert!(history.len() <= 52, "{nx}: {} snapshots", history.len());
        let end = history.last().unwrap().time * solver.shear_wave_speed;
        assert!(
            end >= nx as f64 * 1e-3 * (1.0 - 1e-12),
            "{nx}: ends at {end} m"
        );
    }
}

/// A run ends on its target time, also where few steps cover it.
///
/// Near the shock the target is 0.95 of `t = u_ref/(cβ·max|∂u/∂x|)`, with the
/// central slope `A sin(kΔx)/Δx` of the sine. Counting whole CFL steps instead
/// would end up to one step later: at 1.06 of the formation time here for β = 1.
#[test]
fn a_run_ends_on_its_target_time() {
    let (nx, h, amplitude) = (64_usize, 1e-3_f64, 1e-3_f64);
    let k = std::f64::consts::TAU / (16.0 * h);
    let grid = Grid::new(nx, 1, 1, h, h, h).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    let initial =
        Array3::from_shape_fn((nx, 1, 1), |[i, _, _]| amplitude * (k * i as f64 * h).sin());
    for beta in [0.1, 0.3, 1.0, 5.0] {
        let solver = NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            NonlinearSWEConfig {
                nonlinearity_parameter: beta,
                ..Default::default()
            },
        )
        .unwrap();
        let slope = amplitude * (k * h).sin() / h;
        let target = 0.95 * U_REF / (2.0_f64.sqrt() * beta * slope);
        let end = solver
            .propagate_waves(&initial)
            .unwrap()
            .last()
            .unwrap()
            .time;
        assert!((end / target - 1.0).abs() < 1e-12, "β = {beta}: {end:e} s");
    }
}

/// Parameters and displacements that cannot give a finite run are refused.
#[test]
fn runs_that_cannot_finish_are_refused() {
    let grid = Grid::new(8, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    let solver = |max_dt, dissipation_coeff| {
        NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            NonlinearSWEConfig {
                dissipation_coeff,
                max_dt,
                ..Default::default()
            },
        )
    };
    for (max_dt, dissipation) in [(0.0, 0.0), (f64::NAN, 0.0), (1.0, f64::INFINITY)] {
        assert!(solver(max_dt, dissipation).is_err());
    }
    let solver = solver(f64::INFINITY, 0.0).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut initial = Array3::zeros((8, 4, 4));
        initial[[3, 2, 1]] = bad;
        assert!(solver.propagate_waves(&initial).is_err());
    }
}

/// One step of the fundamental on one x-line, sample by sample: the update that
/// the solver applied before it advanced lines side by side.
fn line_step(u: &[f64], c: f64, beta: f64, dt: f64, dx: f64, dissipation: f64) -> Vec<f64> {
    let n = u.len();
    let (inv_dx, before, after) = (1.0 / dx, |i| (i + n - 1) % n, |i| (i + 1) % n);
    let minmod = |a: f64, b: f64, c: f64| {
        if a > 0.0 && b > 0.0 && c > 0.0 {
            a.min(b).min(c)
        } else if a < 0.0 && b < 0.0 && c < 0.0 {
            a.max(b).max(c)
        } else {
            0.0
        }
    };
    let flux = |u: f64| c.mul_add(u, 0.5 * c * beta * (u * u) / U_REF);
    let advance = |u: &[f64]| -> Vec<f64> {
        let slope = |i: usize| {
            let (left, here, right) = (u[before(i)], u[i], u[after(i)]);
            minmod(
                0.5 * (right - left),
                2.0 * (here - left),
                2.0 * (right - here),
            )
        };
        let face = |i: usize| {
            let below = 0.5f64.mul_add(slope(i), u[i]);
            let above = 0.5f64.mul_add(-slope(after(i)), u[after(i)]);
            if c + c * beta * (0.5 * (below + above)) / U_REF >= 0.0 {
                flux(below)
            } else {
                flux(above)
            }
        };
        (0..n)
            .map(|i| dt.mul_add(-(face(i) - face(before(i))) * inv_dx, u[i]))
            .collect()
    };
    let second = advance(&advance(u));
    let mut new: Vec<f64> = u
        .iter()
        .zip(&second)
        .map(|(u, second)| 0.5f64.mul_add(*u, 0.5 * second))
        .collect();
    if dissipation > 0.0 {
        for i in 0..n {
            let laplacian =
                (2.0f64.mul_add(-new[i], new[after(i)]) + new[before(i)]) * (inv_dx * inv_dx);
            new[i] += dissipation * c * dt * laplacian;
        }
    }
    new
}

/// Lines side by side, and every harmonic in one pass, give the bits of the
/// sample-by-sample update, whatever the instruction set, the number of lines in
/// the last block and the number of tasks.
#[test]
fn a_step_matches_the_sample_by_sample_update_bit_for_bit() {
    use super::super::wave_field::NonlinearElasticWaveField;

    // A linear congruential generator over (−1, 1): rough data reach every branch.
    let mut state = 20_261_226_u64;
    let mut noise = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    };
    for (shape, beta, dissipation) in [
        ((1, 3, 3), 0.1, 0.0),
        ((2, 1, 5), 0.1, 1e-4),
        ((33, 1, 1), 0.4, 0.0),
        ((9, 5, 13), -3.0, 1e-4),
        ((12, 10, 13), 0.3, 0.0),
        ((40, 33, 35), 1.5, 0.0),
    ] {
        let (nx, ny, nz) = shape;
        let (dx, dy, dz) = (1e-3, 0.7e-3, 1.3e-3);
        let grid = Grid::new(nx, ny, nz, dx, dy, dz).unwrap();
        let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
        let solver = NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            NonlinearSWEConfig {
                nonlinearity_parameter: beta,
                dissipation_coeff: dissipation,
                ..Default::default()
            },
        )
        .unwrap();
        let (c, dt) = (solver.shear_wave_speed, 3e-5_f64);

        let mut field = NonlinearElasticWaveField::new(nx, ny, nz, 5);
        let orders = [&mut field.u_fundamental, &mut field.u_second]
            .into_iter()
            .chain(&mut field.u_harmonics)
            .chain([&mut field.u_second_prev])
            .chain(&mut field.u_harmonics_prev);
        for u in orders {
            u.iter_mut().for_each(|x| *x = 2e-3 * noise());
        }
        let old = field.clone();
        solver.update_fundamental_frequency(&mut field, dt);
        solver.generate_harmonics(&mut field, dt);

        for j in 0..ny {
            for k in 0..nz {
                let line: Vec<f64> = (0..nx).map(|i| old.u_fundamental[[i, j, k]]).collect();
                for (i, expected) in line_step(&line, c, beta, dt, dx, dissipation)
                    .into_iter()
                    .enumerate()
                {
                    let u = field.u_fundamental[[i, j, k]];
                    assert_eq!(u.to_bits(), expected.to_bits(), "{shape:?} u1 {i} {j} {k}");
                }
            }
        }

        let interior = |i, n| i > 0 && i + 1 < n;
        for ([i, j, k], &u1) in old.u_fundamental.indexed_iter() {
            // The value, ∇² and the slopes of an order at tₙ.
            let sample = |u: &Array3<f64>| {
                let axis = |up: f64, down: f64, spacing: f64| {
                    let weight = 1.0 / (spacing * spacing);
                    ((up - 2.0 * u[[i, j, k]] + down) * weight, up - down)
                };
                let x = axis(u[[i + 1, j, k]], u[[i - 1, j, k]], dx);
                let y = axis(u[[i, j + 1, k]], u[[i, j - 1, k]], dy);
                let z = axis(u[[i, j, k + 1]], u[[i, j, k - 1]], dz);
                (u[[i, j, k]], x.0 + y.0 + z.0, [x.1, y.1, z.1])
            };
            for order in 2..=5 {
                let (now, before) = if order == 2 {
                    (&old.u_second, &old.u_second_prev)
                } else {
                    (
                        &old.u_harmonics[order - 3],
                        &old.u_harmonics_prev[order - 3],
                    )
                };
                let mut expected = before[[i, j, k]];
                if interior(i, nx) && interior(j, ny) && interior(k, nz) {
                    let (_, laplacian_u1, slope_u1) = sample(&old.u_fundamental);
                    let (u, laplacian, _) = sample(now);
                    let source = if order == 2 {
                        beta * u1 * laplacian_u1
                    } else {
                        let lower = old.get_harmonic(order - 1);
                        let (lower, laplacian_lower, slope_lower) = sample(lower);
                        let products = u1 * laplacian_lower + lower * laplacian_u1;
                        if order == 3 {
                            let mixed = |axis: usize, h: f64| {
                                slope_u1[axis] * slope_lower[axis] * (0.25 * (1.0 / (h * h)))
                            };
                            let mixed = mixed(0, dx) + mixed(1, dy) + mixed(2, dz);
                            beta * (products + 2.0 * mixed)
                        } else {
                            beta.powi(order as i32 - 1) / order as f64 * products
                        }
                    };
                    let acceleration = c.powi(2) * laplacian + source;
                    expected = 2.0 * u - expected + dt * dt * acceleration;
                }
                let u = field.get_harmonic(order)[[i, j, k]];
                assert_eq!(
                    u.to_bits(),
                    expected.to_bits(),
                    "{shape:?} u{order} {i} {j} {k}"
                );
            }
        }
    }
}
