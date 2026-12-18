//! The absorbing branch of the PSTD k-space gate (#1864).

use super::{fourier_limit, peak_after, two_speed_medium, C_HIGH, DX, N};
use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig};
use crate::forward::pstd::PSTDSolver;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_source::GridSource;

/// κ-corrected (`c_ref = c_max`) PSTD with a power law of `alpha_db`
/// dB/(MHz^1.5·cm), `y = 1.5`, causal dispersion.
fn build(dt: f64, alpha_db: f64) -> KwaversResult<PSTDSolver> {
    let grid = Grid::new(N, N, N, DX, DX, DX)?;
    let medium = two_speed_medium(&grid);
    let mut config = PSTDConfig {
        dt,
        nt: 400,
        boundary: BoundaryConfig::None,
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: Some(alpha_db),
            alpha_power: 1.5,
        },
        ..Default::default()
    };
    config.anti_aliasing.enabled = false;
    PSTDSolver::new(config, grid, &medium, GridSource::new_empty())
}

/// Largest step `build` admits, by bisection on construction.
fn admitted_limit(alpha_db: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 4.0 * fourier_limit());
    assert!(build(hi, alpha_db).is_err(), "no finite bound up to 4x");
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if build(mid, alpha_db).is_ok() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

#[test]
fn power_law_pstd_refuses_the_step_the_lossless_gate_admitted() {
    // Before #1864 the κ-corrected gate was the lossless one, infinite for
    // c_ref = c_max: α = 20 at the κ = 1 Fourier limit was admitted and grew
    // without bound (the issue's probe: 1.9e91).
    let Err(err) = build(fourier_limit(), 20.0) else {
        panic!("a step past the absorbing bound must be refused");
    };
    let message = err.to_string();
    assert!(message.contains("k-space stability limit"), "{message}");
    assert!(message.contains("power-law absorption"), "{message}");
}

/// The bound is sharp on this medium: with the gate bypassed, 1.05x of it
/// grew to 3.6e27 (α = 0.75) and 1.6e33 (α = 20) in 300 steps, while 0.98x
/// stays below the initial amplitude.
#[test]
fn power_law_pstd_is_bounded_inside_the_absorbing_limit() {
    for alpha_db in [0.75, 20.0] {
        let limit = admitted_limit(alpha_db);
        assert!(limit.is_finite() && limit > 0.0, "α {alpha_db}: {limit}");
        let mut solver = build(0.98 * limit, alpha_db).unwrap();
        let peak = peak_after(&mut solver, 300);
        assert!(
            peak.is_finite() && peak <= 1.0 + 1e-9,
            "α {alpha_db}: 0.98x of {limit:.3e} s grew to {peak}"
        );
    }
    // Stronger loss tightens the bound below the κ = 1 Fourier limit.
    assert!(admitted_limit(20.0) < fourier_limit());
    assert!(admitted_limit(20.0) < admitted_limit(0.75));
}

#[test]
fn lossless_pstd_keeps_the_unbounded_corrected_gate() {
    // Zero loss folds to the lossless gate: c_ref = c_max admits any step.
    assert!(build(3.0 * fourier_limit(), 0.0).is_ok());
    let _ = C_HIGH;
}
