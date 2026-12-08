//! Solver Stability Tests — production solvers, not arithmetic (#1360).
//!
//! # What changed, and why
//!
//! This file previously "verified" stability with properties that never
//! touched a solver: the CFL property computed `ν = c·dt/dx` from a `dt`
//! the test itself had defined as `cfl·dx/c` (so `ν = cfl` by algebra),
//! the Parseval property compared `N²` with `N²`, and the PML properties
//! checked that the test's own σ-profile formula is monotone. Such tests
//! pass for *any* state of the production code — including a solver that
//! blows up on the first step — so they certified nothing.
//!
//! Every property below now drives the **production** code:
//!
//! * `prop_fdtd_field_remains_bounded_under_cfl` builds the production
//!   `FdtdSolver` on randomised media/grids, seeds a Gaussian pulse, steps
//!   it, and asserts the field stays bounded with its energy in a wide
//!   physical band. A broken update (wrong sign, wrong coefficient,
//!   unstable stencil) violates this within a few dozen steps.
//! * The `FdtdConfig` validation properties call the production
//!   `FdtdConfig::validate` — retained from the old file, because those
//!   ones genuinely exercised production code.
//! * `cpml_absorbs_outgoing_pulse` runs the production solver twice —
//!   once against its reflecting default boundary, once with the
//!   production CPML enabled — and asserts the CPML run's late-time field
//!   is a small fraction of the reflecting run's. Zeroing the CPML
//!   damping (the historical a = 0 failure mode) makes the two runs
//!   coincide and fails this test.
//!
//! ## CFL condition (von Neumann)
//!
//! For the explicit staggered leapfrog scheme in 3D the Courant number
//! must satisfy `ν = c·Δt/Δx ≤ 1/√3` at 2nd order, with the limit falling
//! as the stencil widens (`1/(√3·Σ|cₙ|)`). Properties here keep
//! `ν ≤ 0.45/√3`, below every staggered limit up to 8th order.
//!
//! **References**: Courant, Friedrichs & Lewy (1928), Math. Ann. 100;
//! Roden & Gedney (2000), Microwave Opt. Technol. Lett. 27(5).

use kwavers_boundary::cpml::CPMLConfig;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_solver::fdtd::{FdtdConfig, FdtdSolver};
use kwavers_source::GridSource;
use proptest::prelude::*;

/// 3D FDTD CFL upper bound at 2nd order: 1/√3 (von Neumann).
const CFL_3D_MAX: f64 = 0.577_350_269_189_625_8;

/// Valid spatial orders for the default (staggered) config path.
const VALID_SPATIAL_ORDERS: [usize; 4] = [2, 4, 6, 8];

/// Build a production FDTD solver on an `n³` grid seeded with a centred
/// Gaussian pressure pulse of amplitude `amplitude`, at rest.
fn seeded_fdtd_solver(
    n: usize,
    dx: f64,
    c0: f64,
    rho0: f64,
    spatial_order: usize,
    cfl_factor: f64,
    dt: f64,
    steps: usize,
    amplitude: f64,
) -> KwaversResult<FdtdSolver> {
    let grid = Grid::new(n, n, n, dx, dx, dx)?;
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let config = FdtdConfig {
        spatial_order,
        staggered_grid: true,
        cfl_factor,
        dt,
        nt: steps,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty())?;

    let centre = (n / 2) as f64;
    let sigma_cells = 2.5_f64;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let r2 = (i as f64 - centre).powi(2)
                    + (j as f64 - centre).powi(2)
                    + (k as f64 - centre).powi(2);
                solver.fields.p[[i, j, k]] =
                    amplitude * (-r2 / (2.0 * sigma_cells * sigma_cells)).exp();
            }
        }
    }
    Ok(solver)
}

fn max_abs_p(solver: &FdtdSolver) -> f64 {
    solver.fields.p.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
}

fn pressure_energy(solver: &FdtdSolver) -> f64 {
    solver.fields.p.iter().map(|&p| p * p).sum()
}

// ============================================================================
// Production FDTD boundedness under the CFL condition
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, ..ProptestConfig::default() })]

    /// For any subcritical step, the production leapfrog run must stay
    /// bounded: every value finite, peak pressure within a decade of the
    /// seeded peak, and pressure energy within a wide band of its initial
    /// value (the pulse spreads and reflects, but a stable lossless scheme
    /// neither explodes nor dissipates it away in 40 steps).
    #[test]
    fn prop_fdtd_field_remains_bounded_under_cfl(
        sound_speed in 300.0..3000.0_f64,
        dx in 5.0e-4..2.0e-3_f64,
        cfl_factor in 0.1..0.45_f64,
        order_idx in 0usize..2,
    ) {
        let spatial_order = [2usize, 4][order_idx];
        let rho0 = 1000.0_f64;
        let amplitude = 1.0e4_f64;
        let steps = 40usize;
        // ν = cfl_factor/√3 ≤ 0.26 — below the staggered limit at both
        // orders (0.577 at 2nd, 0.495 at 4th).
        let dt = cfl_factor / 3.0_f64.sqrt() * dx / sound_speed;

        let mut solver = seeded_fdtd_solver(
            10, dx, sound_speed, rho0, spatial_order, cfl_factor, dt, steps, amplitude,
        ).expect("subcritical configuration must construct");

        let e0 = pressure_energy(&solver);
        prop_assert!(e0 > 0.0, "seeded pulse must carry energy");

        for _ in 0..steps {
            solver.step_forward().expect("step must succeed");
        }

        prop_assert!(
            solver.fields.p.iter().all(|v| v.is_finite()),
            "field went non-finite in 40 subcritical steps (c={sound_speed}, dx={dx}, order={spatial_order})"
        );
        let peak = max_abs_p(&solver);
        prop_assert!(
            peak <= 10.0 * amplitude,
            "peak pressure {peak:.3e} exceeded 10x the seeded amplitude {amplitude:.1e} \
             (c={sound_speed}, dx={dx}, order={spatial_order})"
        );
        let ratio = pressure_energy(&solver) / e0;
        prop_assert!(
            (1.0e-3..=50.0).contains(&ratio),
            "pressure-energy ratio {ratio:.3e} outside [1e-3, 50] \
             (c={sound_speed}, dx={dx}, order={spatial_order})"
        );
    }
}

// ============================================================================
// Production FdtdConfig validation (retained: these call production code)
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn prop_fdtd_config_validation_rejects_invalid_cfl(
        bad_cfl in (CFL_3D_MAX + 1e-6)..(CFL_3D_MAX + 1.0)
    ) {
        let config = FdtdConfig {
            cfl_factor: bad_cfl,
            ..FdtdConfig::default()
        };

        let message = match config.validate() {
            Ok(()) => panic!("FdtdConfig must reject unstable CFL factor {}", bad_cfl),
            Err(e) => e.to_string(),
        };
        prop_assert!(message.contains("cfl_factor"),
            "rejection must name the cfl_factor field, got: {}", message);
        prop_assert!(message.contains(&format!("{}", bad_cfl)),
            "rejection must echo the offending value {}, got: {}", bad_cfl, message);
    }

    #[test]
    fn prop_fdtd_config_validation_accepts_valid_cfl(
        valid_cfl in 1.0e-6..CFL_3D_MAX
    ) {
        let config = FdtdConfig {
            cfl_factor: valid_cfl,
            ..FdtdConfig::default()
        };

        config
            .validate()
            .unwrap_or_else(|e| panic!(
                "FdtdConfig must accept valid CFL factor {} ≤ {}: {:?}",
                valid_cfl, CFL_3D_MAX, e
            ));
    }

    #[test]
    fn prop_invalid_spatial_order_rejected(
        invalid_order in 1usize..100
    ) {
        prop_assume!(!VALID_SPATIAL_ORDERS.contains(&invalid_order));

        let config = FdtdConfig {
            spatial_order: invalid_order,
            cfl_factor: 0.3,
            ..FdtdConfig::default()
        };

        let message = match config.validate() {
            Ok(()) => panic!("FdtdConfig must reject invalid spatial order {}", invalid_order),
            Err(e) => e.to_string(),
        };
        prop_assert!(message.contains("spatial_order"),
            "rejection must name the spatial_order field, got: {}", message);
        prop_assert!(message.contains(&invalid_order.to_string()),
            "rejection must echo the offending value {}, got: {}", invalid_order, message);
    }

    #[test]
    fn prop_valid_spatial_orders_accepted(
        order_idx in 0usize..4
    ) {
        let order = VALID_SPATIAL_ORDERS[order_idx];
        let config = FdtdConfig {
            spatial_order: order,
            cfl_factor: 0.3,
            ..FdtdConfig::default()
        };

        config
            .validate()
            .unwrap_or_else(|e| panic!(
                "FdtdConfig must accept valid spatial order {}: {:?}",
                order, e
            ));
    }
}

// ============================================================================
// Production CPML absorption
// ============================================================================

/// The production CPML must absorb an outgoing pulse: after ~2 domain
/// crossings, the CPML run's peak pressure is a small fraction of the
/// reflecting-boundary run's. Both runs use the production solver; the
/// only difference is `enable_cpml` with the production `CPMLBoundary`.
#[test]
fn cpml_absorbs_outgoing_pulse() -> KwaversResult<()> {
    let n = 32usize;
    let dx = 1.0e-3_f64;
    let c0 = 1500.0_f64;
    let rho0 = 1000.0_f64;
    let cfl_factor = 0.3_f64;
    let dt = cfl_factor * dx / c0;
    let steps = 240usize; // 48 µs ≈ 2.25 domain crossings
    let amplitude = 1.0e5_f64;

    let run = |with_cpml: bool| -> KwaversResult<f64> {
        let mut solver = seeded_fdtd_solver(n, dx, c0, rho0, 2, cfl_factor, dt, steps, amplitude)?;
        if with_cpml {
            solver.enable_cpml(CPMLConfig::with_thickness(8), dt, c0)?;
        }
        for _ in 0..steps {
            solver.step_forward()?;
        }
        Ok(max_abs_p(&solver))
    };

    let peak_reflecting = run(false)?;
    let peak_cpml = run(true)?;

    assert!(
        peak_reflecting > 0.1 * amplitude,
        "reflecting run should retain a substantial field after 2 crossings: \
         peak {peak_reflecting:.3e} vs seeded {amplitude:.1e}"
    );
    assert!(
        peak_cpml < 0.25 * peak_reflecting,
        "CPML peak {peak_cpml:.3e} must be < 25% of the reflecting peak \
         {peak_reflecting:.3e} after 2 crossings"
    );
    assert!(
        peak_cpml < 0.05 * amplitude,
        "CPML peak {peak_cpml:.3e} must be < 5% of the seeded amplitude {amplitude:.1e}"
    );

    Ok(())
}
