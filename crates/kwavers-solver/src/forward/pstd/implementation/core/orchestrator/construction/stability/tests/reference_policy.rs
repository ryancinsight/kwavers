//! The selectable reference sound speed (#1865): k-Wave
//! `medium.sound_speed_ref` (`'min'`, `'mean'`, `'max'` or a number, default
//! `'max'`) and the k-space gate on the `c_ref` it selects.

use super::{peak_after, two_speed_medium, C_HIGH, C_LOW, DX, N};
use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig, ReferenceSoundSpeed};
use crate::forward::pstd::PSTDSolver;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_source::GridSource;
use leto::Array3;

/// `c_ref` of each policy on the two-speed medium: 4 of 16 x-planes at
/// `C_LOW`, the rest at `C_HIGH`, so the mean is `(4·1500 + 12·3000)/16`.
const C_MEAN: f64 = 2625.0;

fn build(dt: f64, policy: ReferenceSoundSpeed) -> KwaversResult<PSTDSolver> {
    let grid = Grid::new(N, N, N, DX, DX, DX)?;
    let medium = two_speed_medium(&grid);
    let mut config = PSTDConfig {
        dt,
        nt: 400,
        boundary: BoundaryConfig::None,
        reference_sound_speed: policy,
        ..Default::default()
    };
    config.anti_aliasing.enabled = false;
    PSTDSolver::new(config, grid, &medium, GridSource::new_empty())
}

/// k-Wave `checkStability.m`, lossless branch, written out independently of
/// `kspace_time_step_limit`: `2/(c_ref·k_max)·asin(c_ref/c_max)` with
/// `k_max = √3·π/dx` on the even `N³` grid.
fn kwave_bound(c_ref: f64) -> f64 {
    let k_max = 3.0_f64.sqrt() * std::f64::consts::PI / DX;
    2.0 / (c_ref * k_max) * (c_ref / C_HIGH).asin()
}

#[test]
fn each_policy_builds_kappa_on_its_documented_speed() {
    // A step every policy admits: half the Min bound. `asin(c/c_max)/c`
    // grows with `c`, so the Min bound is the smallest of the four.
    let dt = 0.5 * kwave_bound(C_LOW);
    for (policy, expected) in [
        (ReferenceSoundSpeed::Max, C_HIGH),
        (ReferenceSoundSpeed::Mean, C_MEAN),
        (ReferenceSoundSpeed::Min, C_LOW),
        (ReferenceSoundSpeed::Value(2000.0), 2000.0),
    ] {
        let Ok(solver) = build(dt, policy) else {
            panic!("{policy:?} must admit dt = {dt:e}");
        };
        assert_eq!(solver.c_ref, expected, "{policy:?}");
    }
    assert_eq!(
        PSTDConfig::default().reference_sound_speed,
        ReferenceSoundSpeed::Max
    );
}

#[test]
fn the_gate_bounds_the_step_on_the_selected_reference_speed() {
    // With c_ref = c_max the κ-corrected operator has no lossless bound; a
    // reference below c_max gives k-Wave's finite one, which the gate must
    // enforce at the c_ref the operator was built with.
    for c_ref in [C_MEAN, C_LOW, 2000.0] {
        let policy = if c_ref == C_MEAN {
            ReferenceSoundSpeed::Mean
        } else if c_ref == C_LOW {
            ReferenceSoundSpeed::Min
        } else {
            ReferenceSoundSpeed::Value(c_ref)
        };
        let bound = kwave_bound(c_ref);
        let Err(err) = build(1.01 * bound, policy) else {
            panic!("{policy:?}: 1.01x the c_ref = {c_ref} bound must be refused");
        };
        assert!(err.to_string().contains("k-space stability limit"), "{err}");
        assert!(build(0.99 * bound, policy).is_ok(), "{policy:?} at 0.99x");
        // The default admits the same step: its bound is infinite.
        assert!(build(1.01 * bound, ReferenceSoundSpeed::Max).is_ok());
    }

    // Inside the Mean bound the run stays bounded.
    let mut inside = build(0.98 * kwave_bound(C_MEAN), ReferenceSoundSpeed::Mean).unwrap();
    let peak = peak_after(&mut inside, 300);
    assert!(
        peak.is_finite() && peak < 50.0,
        "Mean at 0.98x grew to {peak}"
    );
}

#[test]
fn a_non_physical_reference_speed_is_refused() {
    // Before #1865 the gate checked only finiteness: c_ref = 0 built κ = 1 on
    // a corrected operator and c_ref < 0 passed straight through.
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let c0 = Array3::from_elem([N, N, N], C_HIGH);
    let config = PSTDConfig {
        dt: 0.5 * kwave_bound(C_LOW),
        ..Default::default()
    };
    for bad in [0.0, -0.0, -C_HIGH, f64::NAN, f64::INFINITY] {
        let err = super::super::validate(&config, &grid, bad, &c0, None).unwrap_err();
        assert!(
            err.to_string().contains("reference_sound_speed"),
            "{bad}: {err}"
        );
    }
    for bad in [0.0, -C_HIGH, f64::NAN, f64::INFINITY] {
        let Err(err) = build(config.dt, ReferenceSoundSpeed::Value(bad)) else {
            panic!("Value({bad}) must be refused");
        };
        assert!(
            err.to_string().contains("reference_sound_speed"),
            "{bad}: {err}"
        );
    }
}
