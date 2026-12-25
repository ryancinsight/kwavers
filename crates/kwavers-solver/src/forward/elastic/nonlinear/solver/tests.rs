use super::super::config::NonlinearSWEConfig;
use super::super::material::HyperelasticModel;
use super::NonlinearElasticWaveSolver;
use kwavers_core::constants::acoustic_parameters::{DB_TO_NP, WATER_ABSORPTION_ALPHA_0};
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use leto::Array3;

/// CFL stability factor used internally by [`NonlinearElasticWaveSolver::calculate_time_step_for_amplitude`].
const CFL: f64 = 0.45;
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
/// With default config (β=0.1, max_strain=1.0, Δx=1 mm, max_dt=9.0×10⁻⁷ s):
/// - `max_abs_u = 1.0 × 10⁻³ m = u_ref` → `max_u_over_ref = 1.0`
/// - `c_max = 1500 × 1.1 = 1650 m/s`
/// - `dt_cfl = 0.45 × 0.001 / 1650 ≈ 2.727 × 10⁻⁷ s < max_dt`
///   → `dt = dt_cfl` (cap does not apply)
#[test]
fn cfl_time_step_matches_analytical_formula() {
    let grid = Grid::new(16, 16, 16, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let config = NonlinearSWEConfig {
        max_dt: 1.0, // let the CFL limit govern dt
        ..Default::default()
    };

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
/// With Δx = 0.1 m (100 mm):
/// - `dt_cfl = 0.45 × 0.1 / 1650 ≈ 2.727 × 10⁻⁵ s >> max_dt = 9.0 × 10⁻⁷ s`
///   → `dt = max_dt = 9.0 × 10⁻⁷ s`
#[test]
fn cfl_time_step_capped_by_max_dt_for_coarse_grid() {
    let dx_coarse = 0.1_f64; // 100 mm → dt_cfl >> max_dt
    let grid = Grid::new(16, 16, 16, dx_coarse, dx_coarse, dx_coarse).unwrap();
    let medium = HomogeneousMedium::soft_tissue(1000.0, 0.49, &grid);
    let material = HyperelasticModel::neo_hookean_soft_tissue();
    let config = NonlinearSWEConfig::default(); // max_dt = 9.0e-7

    let solver = NonlinearElasticWaveSolver::new(&grid, &medium, material, config).unwrap();
    let dt = solver.calculate_time_step();

    // dt_cfl = 0.45 * 0.1 / 1650 ≈ 2.727e-5 >> max_dt; cap applies.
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
        max_dt: 1e-7,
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
/// For Δx = 1 mm, NX = 16, β = 0.05, max_dt = 1e-7 s, initial amplitude = 1e-6 m:
///
/// `domain_time = NX · Δx / c₀ = 16 × 0.001 / 1500 ≈ 1.067 × 10⁻⁵ s`
///
/// `dt = min(CFL·Δx/c_max, max_dt)`:
///   - `c_max = 1500 × (1 + 0.05 × (1e-6/1e-3)) ≈ 1500.075 m/s`
///   - `dt_cfl ≈ 0.45 × 0.001 / 1500.075 ≈ 3.0×10⁻⁷ s`
///   - `dt = min(3.0e-7, 1e-7) = 1e-7 s`
///
/// `n_steps = steps_covering(simulation_time, dt)` ≥ 2, `final_time = n_steps × dt`.
/// We verify `final_time ≈ domain_time` to within one step tolerance.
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
    //   t_shock = u_ref / (c*beta*grad) = 1e-3 / (1500*0.05*5e-4) ≈ 0.02667 s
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
    // The first step count whose quotient lands above the integer, so a bare
    // `ceil` takes one step too many.
    let (k, max_dt) = (40..400_usize)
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
    field.u_fundamental.fill(1.0);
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
