//! Blake, Neppiras and Flynn criteria: analytical formulas and guards.

use super::*;
use kwavers_core::constants::cavitation::FLYNN_COLLAPSE_COEFFICIENT;

/// Blake threshold: acoustic amplitude = P_0 − P_B where
/// P_B = P_v − (4σ/(3R_0)) · √(2σ/(3 P_g0 R_0))
/// and P_g0 = P_0 − P_v + 2σ/R_0.
///
/// For 5 µm bubble in water at 20 °C (SSOT: P₀=101325 Pa, Pᵥ=2339 Pa, σ=0.0728 N/m):
/// P_g0 = (101325 − 2339) + 2·0.0728/5e-6 = 98986 + 29120 = 128106 Pa
/// α = √(2σ/(3·P_g0·R_0)) = √(0.1456/1.9216) ≈ 0.27527
/// threshold = (P_0 − P_v) + (4σ/(3R_0))·α = 98986 + 19413·0.27527 ≈ 104328 Pa
#[test]
fn blake_threshold_matches_analytical_formula() {
    let p_g0 = P0 - PV + 2.0 * SIGMA / R0;
    let p_blake = PV - (4.0 * SIGMA / (3.0 * R0)) * (2.0 * SIGMA / (3.0 * p_g0 * R0)).sqrt();
    let expected = P0 - p_blake;
    let got = blake_threshold(SIGMA, R0, P0, PV);
    // Primary correctness check: output equals the analytical formula evaluated at SSOT constants.
    assert!(
        (got - expected).abs() < 1.0,
        "Blake threshold: got {got:.1} expected {expected:.1}"
    );
    // Numerical sanity: threshold must be positive (stable nuclei need rarefaction to cavitate)
    assert!(got > 0.0, "Blake threshold must be positive (got {got:.1})");
    // Range check: threshold > (P₀ − Pᵥ) because surface tension adds a positive offset.
    assert!(got > P0 - PV - 1.0, "Blake > P_0 − P_v for finite R_0");
}

/// Blake critical radius R_c = R_0·√(3 P_g0 R_0/(2σ)) (Theorem 5.3), the
/// companion saddle-point quantity to the Blake threshold.
#[test]
fn blake_critical_radius_matches_theorem() {
    let p_g0 = P0 - PV + 2.0 * SIGMA / R0;
    let expected = R0 * (3.0 * p_g0 * R0 / (2.0 * SIGMA)).sqrt();
    let got = blake_critical_radius(SIGMA, R0, P0, PV);
    assert!(
        (got - expected).abs() < 1e-15,
        "R_c: got {got:e} expected {expected:e}"
    );
    // The critical radius exceeds the equilibrium radius (the bubble must grow
    // past equilibrium to cross the instability saddle).
    assert!(
        got > R0,
        "Blake critical radius {got:e} must exceed R_0 {R0:e}"
    );
    // Non-physical surface tension / radius ⇒ no finite saddle.
    assert!(blake_critical_radius(0.0, R0, P0, PV).is_infinite());
    assert!(blake_critical_radius(SIGMA, 0.0, P0, PV).is_infinite());
}

/// Neppiras threshold: P_N = 0.5 · ((P₀ − Pᵥ) + 2σ/R₀).
///
/// With SSOT constants (P₀=101325 Pa, Pᵥ=2339 Pa, σ=0.0728 N/m, R₀=5 µm):
/// 0.5 · (98986 + 29120) = 0.5 · 128106 = 64053.0 Pa.
#[test]
fn neppiras_threshold_matches_analytical_formula() {
    let expected = 0.5 * ((P0 - PV) + 2.0 * SIGMA / R0);
    let got = neppiras_threshold(P0, PV, SIGMA, R0);
    // Primary correctness check: output equals the analytical formula evaluated at SSOT constants.
    assert!(
        (got - expected).abs() < 1.0,
        "Neppiras threshold: got {got:.1} expected {expected:.1}"
    );
    // Range check: threshold must lie in (0, P0) for physically reasonable parameters.
    assert!(
        got > 0.0 && got < P0,
        "Neppiras threshold out of range: {got:.1}"
    );
}

/// Flynn threshold: P_F = α·(P₀ + 2σ/R₀) − Pᵥ, where α=0.83.
///
/// Analytical: 0.83·(101325 + 29120) − 2330 = 0.83·130445 − 2330 ≈ 105939 Pa.
#[test]
fn flynn_threshold_matches_analytical_formula() {
    let expected = FLYNN_COLLAPSE_COEFFICIENT * (P0 + 2.0 * SIGMA / R0) - PV;
    let got = flynn_threshold(P0, PV, SIGMA, R0);
    assert!(
        (got - expected).abs() < 1.0,
        "Flynn threshold: got {got:.1} expected {expected:.1}"
    );
}

/// `flynn_criterion`: violent collapse when R_max/R₀ > 2.
#[test]
fn flynn_criterion_true_above_two_and_false_below() {
    assert!(
        flynn_criterion(2.1 * R0, R0),
        "R_max/R0=2.1 must trigger violent collapse"
    );
    assert!(
        !flynn_criterion(1.9 * R0, R0),
        "R_max/R0=1.9 must not trigger violent collapse"
    );
    assert!(
        !flynn_criterion(2.0 * R0, R0),
        "R_max/R0=2.0 exactly is not > 2 → false"
    );
}

/// Blake threshold guard: a non-positive nucleus radius has no finite
/// threshold (the R_0 → 0 limit is ∞, not 0), and a negative surface
/// tension is non-physical. σ = 0 stays on the formula path, where the
/// threshold reduces to P_0 − P_v. NaN radius / surface tension also
/// return ∞: their comparisons are all false, so a `<= 0.0`-form guard
/// waved them through to the formula, whose NaN result the trailing
/// `.max(0.0)` masked into a returned 0.0 (physics review 2026-11-27).
#[test]
fn blake_threshold_infinite_for_nonphysical_inputs() {
    assert!(blake_threshold(SIGMA, 0.0, P0, PV).is_infinite());
    assert!(blake_threshold(SIGMA, -R0, P0, PV).is_infinite());
    assert!(blake_threshold(-SIGMA, R0, P0, PV).is_infinite());
    assert!(blake_threshold(SIGMA, f64::NAN, P0, PV).is_infinite());
    assert!(blake_threshold(f64::NAN, R0, P0, PV).is_infinite());
    let sigma_zero = blake_threshold(0.0, R0, P0, PV);
    assert!(
        (sigma_zero - (P0 - PV)).abs() < 1.0,
        "σ = 0 must stay on the formula path: got {sigma_zero:.1}"
    );
}

/// Neppiras threshold guard: a non-positive nucleus radius ⇒ no finite threshold.
#[test]
fn neppiras_threshold_infinite_for_nonpositive_radius() {
    assert!(neppiras_threshold(P0, PV, SIGMA, 0.0).is_infinite());
    assert!(neppiras_threshold(P0, PV, SIGMA, -R0).is_infinite());
}

/// Flynn threshold guard: a non-positive nucleus radius ⇒ no finite threshold.
#[test]
fn flynn_threshold_infinite_for_nonpositive_radius() {
    assert!(flynn_threshold(P0, PV, SIGMA, 0.0).is_infinite());
    assert!(flynn_threshold(P0, PV, SIGMA, -R0).is_infinite());
}
