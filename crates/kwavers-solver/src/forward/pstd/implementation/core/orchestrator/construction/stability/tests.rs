//! The heterogeneous PSTD k-space gate (#1853).

mod absorbing;
mod reference_policy;

use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig};
use crate::forward::pstd::PSTDSolver;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_source::GridSource;
use leto::Array3;

pub(super) const N: usize = 16;
pub(super) const DX: f64 = 1.0e-3;
pub(super) const C_LOW: f64 = 1500.0;
pub(super) const C_HIGH: f64 = 3000.0;

/// x < 4 slow, the rest fast, uniform density.
pub(super) fn two_speed_medium(grid: &Grid) -> HeterogeneousMedium {
    let mut medium = HeterogeneousMedium::new(grid.nx, grid.ny, grid.nz, false);
    for i in 0..grid.nx {
        for j in 0..grid.ny {
            for k in 0..grid.nz {
                medium.sound_speed[[i, j, k]] = if i < 4 { C_LOW } else { C_HIGH };
                medium.density[[i, j, k]] = 1000.0;
            }
        }
    }
    medium
}

/// The uncorrected (κ = 1) Fourier-PSTD bound `2/(c_max·k_max)`, with
/// `k_max = √3·π/dx` on the even `N³` grid (Liu 1997; k-Wave
/// `checkStability.m` at `c_ref → 0`).
pub(super) fn fourier_limit() -> f64 {
    2.0 / (C_HIGH * 3.0_f64.sqrt() * std::f64::consts::PI / DX)
}

fn build(dt: f64, corrected: bool) -> KwaversResult<PSTDSolver> {
    let grid = Grid::new(N, N, N, DX, DX, DX)?;
    let medium = two_speed_medium(&grid);
    let mut config = PSTDConfig {
        dt,
        nt: 400,
        boundary: BoundaryConfig::None,
        ..Default::default()
    };
    config.spectral_correction.enabled = corrected;
    config.anti_aliasing.enabled = false;
    PSTDSolver::new(config, grid, &medium, GridSource::new_empty())
}

/// Peak |p| after `steps` steps from a checkerboard, the pattern the top mode
/// projects onto.
pub(super) fn peak_after(solver: &mut PSTDSolver, steps: usize) -> f64 {
    let p = Array3::from_shape_fn(
        [N, N, N],
        |[i, j, k]| {
            if (i + j + k) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        },
    );
    let zero = Array3::<f64>::zeros([N, N, N]);
    solver
        .assign_acoustic_state(p.view(), [zero.view(), zero.view(), zero.view()])
        .unwrap();
    for _ in 0..steps {
        solver.step_forward().unwrap();
    }
    solver.fields.p.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

#[test]
fn uncorrected_pstd_refuses_a_step_past_the_bound_and_is_bounded_inside() {
    // Before #1853 PSTD had no stability gate: 1.05x was accepted and grew.
    let limit = fourier_limit();
    // `expect_err` would print the whole solver on failure.
    let Err(err) = build(1.05 * limit, false) else {
        panic!("a step past the bound must be refused");
    };
    assert!(err.to_string().contains("k-space stability limit"), "{err}");
    assert!(
        build(1.001 * limit, false).is_err(),
        "0.1% past the bound must be refused"
    );

    let mut inside = build(0.98 * limit, false).unwrap();
    let peak = peak_after(&mut inside, 300);
    assert!(peak.is_finite() && peak < 50.0, "0.98x grew to {peak}");
}

#[test]
fn kappa_built_on_the_maximum_speed_admits_any_step() {
    // PSTD (and FDTD, #1865) build κ with c_ref = c_max, for which the
    // k-space bound is infinite: the gate must use that same c_ref.
    let mut solver = build(1.5 * fourier_limit(), true).unwrap();
    let peak = peak_after(&mut solver, 300);
    assert!(
        peak.is_finite() && peak < 50.0,
        "κ-corrected 1.5x grew to {peak}"
    );
}

#[test]
fn non_finite_sound_speed_is_refused() {
    // `dt > limit` is false for a NaN limit and `f64::max` drops a NaN from
    // the c_max fold, so before the finiteness check a NaN sound speed, or
    // a NaN reference speed, passed the gate.
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let mut config = PSTDConfig {
        dt: 0.5 * fourier_limit(),
        ..Default::default()
    };
    let mut c0 = Array3::from_elem([N, N, N], C_HIGH);
    for corrected in [false, true] {
        config.spectral_correction.enabled = corrected;
        assert!(super::validate(&config, &grid, C_HIGH, &c0, None).is_ok());
        let err = super::validate(&config, &grid, f64::NAN, &c0, None).unwrap_err();
        assert!(err.to_string().contains("finite"), "{err}");
        // c ≤ 0 too (#1865): the shared c_max fold refuses it.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -C_HIGH] {
            c0[[7, 7, 7]] = bad;
            let err = super::validate(&config, &grid, C_HIGH, &c0, None).unwrap_err();
            assert!(err.to_string().contains("finite"), "c = {bad}: {err}");
        }
        c0[[7, 7, 7]] = C_HIGH;
    }

    // End to end: the heterogeneous medium passes a non-finite speed through
    // to the sampled c0, and construction refuses it.
    let mut medium = two_speed_medium(&grid);
    medium.sound_speed[[7, 7, 7]] = f64::INFINITY;
    let Err(err) = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()) else {
        panic!("an infinite sound speed must be refused");
    };
    assert!(err.to_string().contains("finite"), "{err}");
}
