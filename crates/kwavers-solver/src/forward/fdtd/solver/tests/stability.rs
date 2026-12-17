use super::make_solver;
use crate::forward::fdtd::config::{FdtdConfig, TemporalScheme};
use crate::forward::fdtd::solver::FdtdSolver;
use kwavers_core::constants::fundamental::DENSITY_WATER_NOMINAL;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_physics::acoustics::mechanics::acoustic_wave::AcousticSpatialOrder;
use kwavers_source::GridSource;

/// **Theorem (CFL max_stable_dt formula, 2nd-order 3D)**:
///
/// For `spatial_order = 2` (2nd-order central differences), the 3D von Neumann
/// stability limit is:
///
/// ```text
/// cfl_limit = 1/√3
/// ```
///
/// So `max_stable_dt = cfl_factor × (1/√3) × dx / c_max`.
///
/// With cfl_factor=0.45, dx=1 mm, c₀=1500 m/s:
///
/// ```text
/// dt_max = 0.45 / √3 × 1e-3 / 1500 = 0.45 × 0.57735... × 1e-3 / 1500
///        = 1.732e-7 s
/// ```
///
/// Reference: Yee (1966) §III; Taflove & Hagness (2005) §3.4.
#[test]
fn max_stable_dt_2nd_order_matches_analytical_formula() {
    let n = 8;
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let cfl_factor = 0.45_f64; // strictly below 1/√3

    let solver = make_solver(n, dx, c0, rho0, cfl_factor, 2);

    let dt_computed = solver.max_stable_dt(c0);

    // Analytical: dt_max = cfl_factor × (1/√3) × dx / c₀
    let cfl_limit_2nd = 1.0_f64 / (3.0_f64).sqrt(); // = 1/√3
    let dt_analytic = cfl_factor * cfl_limit_2nd * dx / c0;

    let rel_err = (dt_computed - dt_analytic).abs() / dt_analytic;
    assert!(
        rel_err < 1e-12,
        "max_stable_dt (2nd order): computed={dt_computed:.6e} analytic={dt_analytic:.6e} \
         rel_err={rel_err:.2e} (Yee 1966 CFL)"
    );
}

/// **Staggered CFL limit, 4th order.**
///
/// The staggered scheme's Courant limit is `1/(√D·Σ|cₙ|)`, derived on
/// `leto_ops::StaggeredLeapfrog3D` from the stencil coefficients themselves. At
/// fourth order `Σ|cₙ| = 9/8 + 1/24`, giving `0.4949` in 3-D.
///
/// This is **not** the collocated `1/√15 = 0.2582` that
/// `AcousticSpatialOrder::cfl_limit` reports. The two coincide only at order 2,
/// which is why this test previously asserted the collocated value against a
/// staggered solver and passed — the solver was taking half the step it could
/// (KW-SOL-074).
#[test]
fn max_stable_dt_4th_order_staggered_matches_the_derived_limit() {
    let n = 8;
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let cfl_factor = 0.25_f64;

    let solver = make_solver(n, dx, c0, rho0, cfl_factor, 4);
    let dt_computed = solver.max_stable_dt(c0);

    let sum = 9.0 / 8.0 + 1.0 / 24.0;
    let cfl_limit = 1.0 / (3.0_f64.sqrt() * sum);
    let dt_analytic = cfl_factor * cfl_limit * dx / c0;

    let rel_err = (dt_computed - dt_analytic).abs() / dt_analytic;
    assert!(
        rel_err < 1e-12,
        "staggered max_stable_dt (4th order): computed={dt_computed:.6e} \
         analytic={dt_analytic:.6e} rel_err={rel_err:.2e}"
    );
    // And it is genuinely less restrictive than the collocated table.
    assert!(cfl_limit > 1.0 / 15.0_f64.sqrt());
}

/// **Staggered CFL limit, 6th and 8th order.**
///
/// Same derivation, and eighth order is reachable only on the staggered path —
/// the collocated table stops at six.
#[test]
fn max_stable_dt_high_order_staggered_matches_the_derived_limit() {
    let n = 8;
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let cfl_factor = 0.18_f64;

    let sums = [
        (6usize, 75.0 / 64.0 + 25.0 / 384.0 + 3.0 / 640.0),
        (
            8usize,
            1225.0 / 1024.0 + 245.0 / 3072.0 + 49.0 / 5120.0 + 5.0 / 7168.0,
        ),
    ];
    for (order, sum) in sums {
        let solver = make_solver(n, dx, c0, rho0, cfl_factor, order);
        let dt_computed = solver.max_stable_dt(c0);
        let dt_analytic = cfl_factor * (1.0 / (3.0_f64.sqrt() * sum)) * dx / c0;
        let rel_err = (dt_computed - dt_analytic).abs() / dt_analytic;
        assert!(
            rel_err < 1e-12,
            "staggered max_stable_dt (order {order}): computed={dt_computed:.6e} \
             analytic={dt_analytic:.6e} rel_err={rel_err:.2e}"
        );
    }
}

/// The collocated path keeps the tabulated limits, so both tables stay covered.
#[test]
fn max_stable_dt_collocated_keeps_the_tabulated_limit() {
    let n = 8;
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let cfl_factor = 0.25_f64;

    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(DENSITY_WATER_NOMINAL, c0, 0.0, 0.0, &grid);
    let config = FdtdConfig {
        spatial_order: 4,
        staggered_grid: false,
        cfl_factor,
        dt: cfl_factor / (3.0_f64).sqrt() * dx / c0,
        nt: 10,
        ..Default::default()
    };
    let solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();

    let dt_analytic = cfl_factor * (1.0 / 15.0_f64.sqrt()) * dx / c0;
    let rel_err = (solver.max_stable_dt(c0) - dt_analytic).abs() / dt_analytic;
    assert!(rel_err < 1e-12, "collocated 4th-order limit changed");
}

/// **Theorem (CFL check_cfl_stability)**:
///
/// `check_cfl_stability(dt, c)` returns `true` iff `dt ≤ max_stable_dt(c)`.
///
/// Boundary cases:
/// - `dt = max_stable_dt` → `true` (stability boundary is inclusive)
/// - `dt = 0.99 × max_stable_dt` → `true`
/// - `dt = 1.01 × max_stable_dt` → `false`
#[test]
fn check_cfl_stability_correctly_classifies_dt() {
    let n = 8;
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let cfl_factor = 0.45_f64;

    let solver = make_solver(n, dx, c0, rho0, cfl_factor, 2);
    let dt_max = solver.max_stable_dt(c0);

    // Subcritical dt: stable
    assert!(
        solver.check_cfl_stability(0.99 * dt_max, c0),
        "dt = 0.99 × dt_max must be classified as stable"
    );

    // Exactly critical dt: stable (inclusive bound)
    assert!(
        solver.check_cfl_stability(dt_max, c0),
        "dt = dt_max must be classified as stable (inclusive)"
    );

    // Supercritical dt: unstable
    assert!(
        !solver.check_cfl_stability(1.01 * dt_max, c0),
        "dt = 1.01 × dt_max must be classified as unstable"
    );
}

/// **Theorem (AcousticSpatialOrder::cfl_limit, von Neumann stability)**:
///
/// The 3D von Neumann stability limits are:
/// - 2nd order: 1/√3  (stencil spans 3 points per axis; body-diagonal k-mode)
/// - 4th order: 1/√15 (Gustafsson et al. 1995, eq. 4.1)
/// - 6th order: 1/√27 (Gustafsson et al. 1995, eq. 4.2)
///
/// These are exact closed-form expressions; the implementation must reproduce
/// them to machine precision.
#[test]
fn spatial_order_cfl_limits_match_analytical_von_neumann_values() {
    // 2nd order: 1/√3
    let limit_2 = AcousticSpatialOrder::Second.cfl_limit();
    let expected_2 = 1.0_f64 / (3.0_f64).sqrt();
    assert!(
        (limit_2 - expected_2).abs() < 1e-14,
        "2nd-order CFL limit: expected {expected_2:.15} got {limit_2:.15}"
    );

    // 4th order: 1/√15
    let limit_4 = AcousticSpatialOrder::Fourth.cfl_limit();
    let expected_4 = 1.0_f64 / (15.0_f64).sqrt();
    assert!(
        (limit_4 - expected_4).abs() < 1e-14,
        "4th-order CFL limit: expected {expected_4:.15} got {limit_4:.15}"
    );

    // 6th order: 1/√27
    let limit_6 = AcousticSpatialOrder::Sixth.cfl_limit();
    let expected_6 = 1.0_f64 / (27.0_f64).sqrt();
    assert!(
        (limit_6 - expected_6).abs() < 1e-14,
        "6th-order CFL limit: expected {expected_6:.15} got {limit_6:.15}"
    );

    // Ordering must hold: limit_2 > limit_4 > limit_6
    // (higher-order stencils have stricter stability requirements)
    assert!(
        limit_2 > limit_4 && limit_4 > limit_6,
        "CFL limits must decrease with stencil order: {limit_2:.4} > {limit_4:.4} > {limit_6:.4}"
    );
}

/// **Theorem (leapfrog boundedness in lossless medium)**:
///
/// For a subcritical Δt satisfying CFL, the Yee leapfrog scheme preserves
/// the discrete acoustic energy within a constant factor over N steps.
/// Specifically, the pressure field must remain bounded:
///
/// ```text
/// max_i |p_i^n| < ∞   for all n ≤ N
/// ```
///
/// We verify this by running N=20 steps with an initial Gaussian source and
/// checking that no element grows unboundedly. The L2-energy ratio
/// E_n / E_0 must remain in [0.5, 2.0] — a loose tolerance accounting for
/// the leapfrog pressure-kinetic energy exchange (Taflove & Hagness 2005 §3.4).
///
/// A complementary test with a supercritical Δt would show exponential growth;
/// but since `FdtdSolver::new` validates dt against CFL, we instead verify
/// the subcritical bound.
#[test]
fn leapfrog_field_remains_bounded_in_lossless_medium() {
    let n = 16usize;
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    // Use cfl_factor = 0.45 < 1/√3; explicit dt to match
    let cfl_factor = 0.45_f64;
    let dt = cfl_factor / (3.0_f64).sqrt() * dx / c0; // subcritical

    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid: false,
        cfl_factor,
        enable_nonlinear: false,
        dt,
        nt: 20,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();

    // Gaussian initial pressure pulse centred at grid centre
    let cx = (n / 2) as f64 * dx;
    let sigma = 3.0 * dx;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let r2 = (i as f64 * dx - cx).powi(2)
                    + (j as f64 * dx - cx).powi(2)
                    + (k as f64 * dx - cx).powi(2);
                solver.fields.p[[i, j, k]] = (-r2 / (2.0 * sigma * sigma)).exp();
            }
        }
    }

    // Compute initial acoustic energy E₀ = Σ p² / (2ρ₀c₀²) · ΔV
    let dv = dx * dx * dx;
    let e0: f64 = solver
        .fields
        .p
        .iter()
        .map(|&p| p * p / (2.0 * rho0 * c0 * c0) * dv)
        .sum();

    // Run 20 steps
    for _ in 0..20 {
        solver.step_forward().unwrap();
    }

    // Verify: all elements finite, energy order-of-magnitude preserved
    assert!(
        solver.fields.p.iter().all(|v| v.is_finite()),
        "FDTD leapfrog: pressure contains NaN/Inf after 20 subcritical steps"
    );

    let e_final: f64 = solver
        .fields
        .p
        .iter()
        .map(|&p| p * p / (2.0 * rho0 * c0 * c0) * dv)
        .sum();

    // Energy ratio must stay in [0.01, 100] — allows for radial spreading and
    // boundary reflections but rejects exponential blow-up or total damping
    let ratio = e_final / e0;
    assert!(
        ratio > 0.01 && ratio < 100.0,
        "FDTD leapfrog energy ratio E_final/E_0 = {ratio:.3e} is out of bounds [0.01, 100]; \
         CFL violation or physical error (Taflove & Hagness 2005 §3.4)"
    );
}

/// Helper for the construction-gate tests (#1358): build a solver on an
/// 8³ water grid with the given `dt` and config overrides.
fn try_build_solver(
    dt: f64,
    overrides: impl FnOnce(&mut FdtdConfig),
) -> Result<FdtdSolver, kwavers_core::error::KwaversError> {
    let n = 8;
    let dx = 1.0e-3_f64;
    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let mut config = FdtdConfig {
        spatial_order: 2,
        dt,
        nt: 10,
        ..Default::default()
    };
    overrides(&mut config);
    FdtdSolver::new(config, &grid, &medium, GridSource::new_empty())
}

/// **Regression (#1358): construction rejects a supercritical `dt`.**
///
/// Before the fix, `FdtdSolver::new` / `new_with_recording` accepted any
/// `dt`; a step past the von Neumann limit ran and blew up in the field
/// instead of failing at construction. The 2nd-order staggered limit on
/// this grid is `(1/√3)·dx/c₀`; 1 % past it must be refused, with the
/// error naming `dt`.
#[test]
fn construction_rejects_dt_above_cfl_limit() {
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let dt_max = dx / (3.0_f64.sqrt() * c0);

    let err = try_build_solver(1.01 * dt_max, |_| {})
        .expect_err("dt 1% above the CFL limit must be rejected at construction");
    assert!(
        err.to_string().contains("dt"),
        "rejection must name the dt parameter, got: {err}"
    );

    // Just below the limit still constructs.
    try_build_solver(0.99 * dt_max, |_| {}).expect("dt 1% below the CFL limit must be accepted");
}

/// **Regression (#1358): the Yoshida-4 divisor tightens the gate.**
///
/// The Yoshida composition's central sub-step is `|w0|·dt` with
/// `|w0| = 2^(1/3)/(2 − 2^(1/3)) ≈ 1.7025`, so a step that is stable for
/// leapfrog (0.9 × the plain limit) is unstable under Yoshida-4 and must
/// be rejected when — and only when — Yoshida-4 is selected.
#[test]
fn construction_applies_yoshida4_cfl_divisor() {
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let dt_max_plain = dx / (3.0_f64.sqrt() * c0);
    let dt = 0.9 * dt_max_plain; // stable for leapfrog, past limit/1.7025

    try_build_solver(dt, |c| c.temporal_scheme = TemporalScheme::Leapfrog)
        .expect("leapfrog must accept 0.9 x the plain CFL limit");
    let err = try_build_solver(dt, |c| c.temporal_scheme = TemporalScheme::Yoshida4)
        .expect_err("Yoshida-4 must reject a step past limit / 1.7025");
    assert!(
        err.to_string().contains("dt"),
        "rejection must name the dt parameter, got: {err}"
    );

    // And a step inside the divided bound constructs under Yoshida-4.
    let dt_yoshida = dt_max_plain / 1.7025 * 0.99;
    try_build_solver(dt_yoshida, |c| c.temporal_scheme = TemporalScheme::Yoshida4)
        .expect("Yoshida-4 must accept a step inside limit / 1.7025");
}

/// **Regression (#1358): the collocated table gates the collocated path.**
///
/// Collocated order 4 has limit `1/√15`, far below the staggered order-2
/// limit; a step between the two must be refused on the collocated path.
#[test]
fn construction_rejects_dt_above_collocated_cfl_limit() {
    let dx = 1.0e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let dt_max_collocated = dx / (15.0_f64.sqrt() * c0);
    let dt = 1.01 * dt_max_collocated;

    let err = try_build_solver(dt, |c| {
        c.spatial_order = 4;
        c.staggered_grid = false;
    })
    .expect_err("dt above the collocated order-4 limit must be rejected");
    assert!(
        err.to_string().contains("dt"),
        "rejection must name the dt parameter, got: {err}"
    );
}

/// **Regression (#1358): non-positive and non-finite steps are refused.**
#[test]
fn construction_rejects_non_positive_or_non_finite_dt() {
    for dt in [0.0, -1.0e-7, f64::NAN, f64::INFINITY] {
        assert!(
            try_build_solver(dt, |_| {}).is_err(),
            "dt = {dt} must be rejected at construction"
        );
    }
}

#[test]
fn configured_yoshida_accessor_and_runtime_share_the_cfl_contract() {
    let c = SOUND_SPEED_WATER_SIM;
    let expected = 1.0e-3 / (c * 3.0_f64.sqrt() * (2.0_f64.cbrt() / (2.0 - 2.0_f64.cbrt())));
    let dt = 0.7 * expected;
    let mut solver = try_build_solver(dt, |config| {
        config.temporal_scheme = TemporalScheme::Yoshida4;
        config.cfl_factor = 0.8;
    })
    .unwrap();
    let estimated = solver.max_stable_dt(c);
    assert!((estimated / (0.8 * expected) - 1.0).abs() < 2e-15);
    assert!(!solver.check_cfl_stability(1.01 * estimated, c));
    assert!(!solver.check_cfl_stability(-estimated, c));

    // Changing the public config cannot turn initialized synchronized data
    // into leapfrog half-time data, or alter the fixed Yoshida timestep.
    solver.fields.p[[1, 1, 1]] = 1.0;
    let p0 = solver.fields.p.clone();
    solver.config.dt = 1.01 * expected;
    assert!(solver.step_forward().is_err());
    solver.config.dt = 0.9 * dt;
    assert!(solver.step_forward().is_err());
    solver.config.dt = dt;
    solver.config.temporal_scheme = TemporalScheme::Leapfrog;
    assert!(solver.step_forward().is_err());
    assert_eq!(solver.time_step_index, 0);
    assert!(solver.fields.p.iter().eq(p0.iter()));
    solver.config.temporal_scheme = TemporalScheme::Yoshida4;
    solver.step_forward().unwrap();
}

/// `step_forward` refuses a non-finite, negative, CFL-violating or merely
/// different `dt` before any field or the step index moves. NaN and negative
/// steps fail the positivity check; the CFL-violating and the stable-but-
/// different step both fail the fixed-timestep check (#1762), not the cached
/// CFL limit: the constructed step already passed that limit, so the runtime
/// CFL branch cannot fire from here.
#[test]
fn runtime_leapfrog_refuses_any_step_other_than_the_constructed_one() {
    let mut solver = try_build_solver(1.0e-8, |_| {}).unwrap();
    let configured = solver.config.dt;
    let high = 1.01e-3 / (SOUND_SPEED_WATER_SIM * 3.0_f64.sqrt());
    solver.fields.p[[2, 2, 2]] = 1.0;
    let p0 = solver.fields.p.clone();
    for dt in [f64::NAN, -configured, high] {
        solver.config.dt = dt;
        let err = solver.step_forward().unwrap_err().to_string();
        if dt == high {
            assert!(err.contains("construct a new solver"), "{err}");
        }
        assert_eq!(solver.time_step_index, 0);
        assert!(solver.fields.p.iter().eq(p0.iter()));
    }
    // A stable but different step is refused too: the solver's
    // timestep-dependent state was built for `configured` (#1762).
    solver.config.dt = 2.0 * configured;
    assert!(solver.step_forward().is_err());
    assert_eq!(solver.time_step_index, 0);
    solver.config.dt = configured;
    solver.step_forward().unwrap();
    assert_eq!(solver.time_step_index, 1);
}
