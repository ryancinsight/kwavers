//! Construction CFL gate of the operator that runs (#1358).
//!
//! - The κ-corrected spectral path is gated by k-Wave's k-space bound
//!   `dt ≤ 2/(c_ref·k_max)·asin(c_ref/c_max)` (Treeby & Cox 2010, J. Biomed.
//!   Opt. 15(2) 021314; k-Wave `checkStability.m`), not by the stencil limit.
//! - Singleton axes take no part in the stencil spacing.
//! - The Yoshida-4 divisor is an admission cap inside the composition edge.

use super::super::time_contract::YOSHIDA4_CFL_DIVISOR;
use crate::forward::fdtd::config::{FdtdConfig, KSpaceCorrectionMode};
use crate::forward::fdtd::kspace_correction::KSpaceFdtdOperators;
use crate::forward::fdtd::solver::FdtdSolver;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;

const N: usize = 16;
const DX: f64 = 1.0e-3;
const C_LOW: f64 = 1500.0;
const C_HIGH: f64 = 3000.0;
/// Cells with `x < SPLIT` are slow, the rest fast.
const SPLIT: usize = 4;

fn spectral_config(dt: f64) -> FdtdConfig {
    FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        kspace_correction: KSpaceCorrectionMode::Spectral,
        dt,
        nt: 400,
        ..Default::default()
    }
}

/// Quarter slow, three quarters fast: `c_ref` (the mean) is below `c_max`.
fn two_speed_medium(grid: &Grid) -> HeterogeneousMedium {
    let mut medium = HeterogeneousMedium::new(grid.nx, grid.ny, grid.nz, false);
    for i in 0..grid.nx {
        for j in 0..grid.ny {
            for k in 0..grid.nz {
                medium.sound_speed[[i, j, k]] = if i < SPLIT { C_LOW } else { C_HIGH };
                medium.density[[i, j, k]] = 1000.0;
            }
        }
    }
    medium
}

/// Mean sound speed: the k-space operators' `c_ref`.
fn reference_speed() -> f64 {
    (SPLIT as f64 * C_LOW + (N - SPLIT) as f64 * C_HIGH) / N as f64
}

/// k-Wave's k-space bound for the two-speed medium on the `N³` grid.
fn kspace_limit() -> f64 {
    let c_ref = reference_speed();
    // Even N: the positive Nyquist wavenumber π/dx on each axis.
    let k_max = 3.0_f64.sqrt() * std::f64::consts::PI / DX;
    2.0 / (c_ref * k_max) * (c_ref / C_HIGH).asin()
}

fn build_two_speed(dt: f64) -> KwaversResult<FdtdSolver> {
    let grid = Grid::new(N, N, N, DX, DX, DX)?;
    let medium = two_speed_medium(&grid);
    FdtdSolver::new(spectral_config(dt), &grid, &medium, GridSource::new_empty())
}

/// Seed the highest-wavenumber pattern, which the top mode projects onto.
fn seed_checkerboard(solver: &mut FdtdSolver) {
    let [nx, ny, nz] = solver.fields.p.shape();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                solver.fields.p[[i, j, k]] = if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
    }
}

fn peak(solver: &FdtdSolver) -> f64 {
    solver.fields.p.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Run the production velocity and pressure kernels at `dt` past the gate:
/// a solver constructed inside the bound gets κ factors built for `dt`, then
/// steps without the construction contract. Returns the final peak.
fn propagate_past_gate(dt: f64, steps: usize) -> f64 {
    let mut solver = build_two_speed(0.5 * kspace_limit()).unwrap();
    solver.kspace_ops = Some(KSpaceFdtdOperators::new(
        N,
        N,
        N,
        DX,
        DX,
        DX,
        reference_speed(),
        dt,
    ));
    seed_checkerboard(&mut solver);
    for _ in 0..steps {
        solver.update_velocity(dt).unwrap();
        solver.update_pressure(dt).unwrap();
    }
    peak(&solver)
}

/// **Regression (#1358): the spectral path is gated by the k-space bound.**
///
/// With `c_max = 3000 m/s` over three quarters of the grid and
/// `c_ref = 2625 m/s`, the k-space bound is `ν = c_max·dt/dx ≈ 0.447`; the
/// second-order staggered stencil limit `1/√3 ≈ 0.577` that gated this path
/// before admitted a step at `ν = 0.52` that grows without bound.
#[test]
fn spectral_construction_uses_kspace_bound() {
    let limit = kspace_limit();
    let stencil_limit = DX / (3.0_f64.sqrt() * C_HIGH);
    assert!(
        limit < 0.8 * stencil_limit,
        "fixture must separate the bounds"
    );

    let between = 0.9 * stencil_limit;
    let err = build_two_speed(between)
        .expect_err("a step past the k-space bound must be refused on the spectral path");
    assert!(err.to_string().contains("dt"), "{err}");
    build_two_speed(1.01 * limit).expect_err("1% past the k-space bound must be refused");
    let solver = build_two_speed(0.99 * limit).expect("1% inside the k-space bound constructs");
    let reported = solver.max_stable_dt(C_HIGH) / solver.config.cfl_factor;
    assert!(
        (reported / limit - 1.0).abs() < 1e-12,
        "{reported} vs {limit}"
    );
}

/// The bound is the edge of the production spectral kernels: bounded at
/// 0.95×, growing at 1.1× and at the step the stencil gate used to admit.
#[test]
fn spectral_kernels_are_bounded_inside_and_grow_outside_the_kspace_bound() {
    let limit = kspace_limit();
    let mut inside = build_two_speed(0.95 * limit).unwrap();
    seed_checkerboard(&mut inside);
    for _ in 0..300 {
        inside.step_forward().unwrap();
    }
    let p_inside = peak(&inside);
    assert!(
        p_inside.is_finite() && p_inside < 10.0,
        "0.95x grew to {p_inside}"
    );

    // 1.1x the bound, and the step the stencil gate admitted (0.9x its limit).
    let old_gate = 0.9 * DX / (3.0_f64.sqrt() * C_HIGH);
    for dt in [1.1 * limit, old_gate] {
        let p = propagate_past_gate(dt, 300);
        assert!(
            !p.is_finite() || p > 1.0e3,
            "{:.3}x the k-space bound must grow, peak {p}",
            dt / limit
        );
    }
}

/// In a homogeneous medium (`c = c_ref`) the κ-corrected leapfrog is stable
/// at any step (k-Wave: `dt_stability_limit = Inf`); the gate no longer
/// refuses twice the stencil limit there.
#[test]
fn homogeneous_spectral_step_is_not_stencil_limited() {
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let medium = HomogeneousMedium::new(1000.0, C_LOW, 0.0, 0.0, &grid);
    let dt = 2.0 * DX / (3.0_f64.sqrt() * C_LOW);
    let mut solver =
        FdtdSolver::new(spectral_config(dt), &grid, &medium, GridSource::new_empty()).unwrap();
    seed_checkerboard(&mut solver);
    for _ in 0..300 {
        solver.step_forward().unwrap();
    }
    let p = peak(&solver);
    assert!(
        p.is_finite() && p < 10.0,
        "homogeneous spectral run grew to {p}"
    );
}

/// **Regression (#1358): singleton axes take no part in the spacing.**
///
/// A (32, 1, 1) line with `dy = dz = dx/10` has the 1-D limit `dx/c`; the
/// gate used `min(dx, dy, dz) = dx/10` and refused 0.9·dx/c.
#[test]
fn singleton_axis_spacing_does_not_tighten_the_gate() {
    let grid = Grid::new(32, 1, 1, DX, 0.1 * DX, 0.1 * DX).unwrap();
    let medium = HomogeneousMedium::new(1000.0, C_LOW, 0.0, 0.0, &grid);
    let config = |dt| FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        dt,
        nt: 10,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(
        config(0.9 * DX / C_LOW),
        &grid,
        &medium,
        GridSource::new_empty(),
    )
    .expect("0.9 dx/c is inside the 1-D limit of a line grid");
    solver.step_forward().unwrap();
    FdtdSolver::new(
        config(1.01 * DX / C_LOW),
        &grid,
        &medium,
        GridSource::new_empty(),
    )
    .expect_err("1.01 dx/c is past the 1-D limit");
}

/// Spectral radius of Yoshida's three-stage KDK composition for
/// `x'' = −x` at step `z = ω·dt`.
fn yoshida4_radius(z: f64) -> f64 {
    let cbrt2 = 2.0_f64.cbrt();
    let w1 = 1.0 / (2.0 - cbrt2);
    let w0 = -cbrt2 / (2.0 - cbrt2);
    let kdk = |h: f64| {
        // K(h/2) D(h) K(h/2) on (x, v).
        let k = [[1.0, 0.0], [-0.5 * h, 1.0]];
        let d = [[1.0, h], [0.0, 1.0]];
        mul(mul(k, d), k)
    };
    let m = mul(mul(kdk(w1 * z), kdk(w0 * z)), kdk(w1 * z));
    let trace = m[0][0] + m[1][1];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let disc = trace * trace - 4.0 * det;
    if disc >= 0.0 {
        let s = disc.sqrt();
        (0.5 * (trace + s)).abs().max((0.5 * (trace - s)).abs())
    } else {
        det.abs().sqrt()
    }
}

fn mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// The Yoshida-4 divisor admits `ω·dt ≤ 2/|w0| ≈ 1.1748`, inside the
/// composition's stability edge `ω·dt ≈ 1.5734` (found here by bisection on
/// the propagator's spectral radius): a conservative admission cap.
#[test]
fn yoshida4_cap_lies_inside_the_composition_edge() {
    let (mut lo, mut hi) = (1.0_f64, 1.8_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if yoshida4_radius(mid) <= 1.0 + 1e-12 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    assert!((lo - 1.573_40).abs() < 1e-5, "composition edge {lo}");
    let cap = 2.0 / YOSHIDA4_CFL_DIVISOR;
    assert!((cap - 1.174_80).abs() < 1e-5, "cap {cap}");
    for i in 1..=200 {
        let z = cap * f64::from(i) / 200.0;
        assert!(
            yoshida4_radius(z) <= 1.0 + 1e-12,
            "unstable inside cap at {z}"
        );
    }
}
