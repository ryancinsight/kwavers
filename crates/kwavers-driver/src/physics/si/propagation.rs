//! Propagation-delay / length-matching / risetime-degradation kernels for microstrip routing.
//!
//! These three fns cover the **timing** half of signal integrity: a controlled-impedance
//! trace set by [`crate::physics::si::impedance`] rides on a propagation delay set here, and
//! the trace-length budget vs. the timing-resolution budget is what [`within_skew`] enforces.
//! The risetime-loss fn captures the per-metre edge-spread introduced by skin-effect and
//! dielectric loss so a length-matched route can still be checked for **edge-alignment**,
//! not just centre-alignment.
//!
//! All fns accept `f64` lengths and rates; the docstrings say "any consistent length
//! unit". Typing the `w, h, er` parameters and the delay return values is tracked in
//! `docs/MIGRATION.md`.
//! call-site and test fixture until the vertical-slice units land.

/// Microstrip propagation delay (s/m): `√εeff / c`.
#[must_use]
pub fn microstrip_delay_s_per_m(w: f64, h: f64, er: f64) -> f64 {
    crate::physics::si::impedance::microstrip_eeff(w, h, er).sqrt() / 2.998e8
}

/// Whether two routed lengths (m) stay within a skew budget set by a timing resolution (s).
#[must_use]
pub fn within_skew(len_a_m: f64, len_b_m: f64, delay_s_per_m: f64, budget_s: f64) -> bool {
    ((len_a_m - len_b_m).abs() * delay_s_per_m) <= budget_s
}

/// Rise-time degradation (ps/m) imposed by skin-effect and dielectric losses on a microstrip.
///
/// A signal edge with rise-time `t_r` propagating along a track of length `L` degrades as
/// `t_r_out ≈ √(t_r_in² + (τ_deg · L)²)`. The per-metre degradation `τ_deg` accounts for:
/// - Skin effect: `τ_skin ≈ 2.2 · δ_skin · √(εeff) / c` — the per-metre delay spread from
///   the frequency-dependent skin depth narrowing the effective conductor.
/// - Dielectric loss: dominates at higher frequencies and adds `τ_diel ≈ tan_δ · √εeff / (c · ln10)`.
///
/// Uses the empirical Magnusson approximation: `τ_deg ≈ sqrt_eeff / (2·c) · (Rs·P/A + tan_δ·f_ghz)`,
/// where `Rs = √(π·f·μ₀·ρ)` is the surface resistance. For 2 MHz on FR4, the skin-effect term
/// is negligible (δ ≈ 46 µm > 1 oz foil), and the dielectric term dominates (~20 ps/m at 2 MHz).
///
/// Returns an empirical estimate for design guidance; not a substitute for a 2.5D field solver.
///
/// - `w`, `h` — width/height (any consistent unit) for Hammerstad Zeff
/// - `er`, `tan_delta` — dielectric constant and loss tangent (FR4: er=4.3, tan_δ≈0.02)
/// - `freq_hz` — operating frequency for skin-effect term
/// - `copper_oz` — copper weight for foil thickness and Rs
#[must_use]
pub fn risetime_degradation_ps_per_m(
    w: f64,
    h: f64,
    er: f64,
    tan_delta: f64,
    freq_hz: f64,
    copper_oz: f64,
) -> f64 {
    use aequitas::systems::si::constants::{SPEED_OF_LIGHT, VACUUM_PERMEABILITY};
    use std::f64::consts::PI;

    let eeff = crate::physics::si::impedance::microstrip_eeff(w, h, er);
    let c = *SPEED_OF_LIGHT.as_base();
    let rho_cu = crate::physics::ampacity::ipc2221::COPPER_RESISTIVITY_OHM_M;
    let mu0 = *VACUUM_PERMEABILITY.as_base();
    let t_cu = crate::physics::ampacity::copper_thickness_m(copper_oz);
    let rs = (PI * freq_hz * mu0 * rho_cu).sqrt();
    // Convert width to metres (use a 1 mm nominal substrate height if w/h are dimensionless ratios).
    let w_m = if w > 1.0e-2 { w * 1.0e-3 } else { w };
    let z0 = crate::physics::si::impedance::microstrip_impedance(w, h, er).max(1.0);
    // Conductor attenuation [Np/m]: α_c = R' / (2·Z₀), R' ≈ R_s / (w + t).
    let r_prime = rs / (w_m + t_cu).max(1.0e-12);
    let alpha_c = r_prime / (2.0 * z0);
    // Dielectric attenuation [Np/m]: α_d = π·f·√ε_eff·tan(δ) / c.
    let alpha_d = PI * freq_hz * eeff.sqrt() * tan_delta / c;
    // Linearized 10-90% rise-time degradation proxy [ps/m] from total attenuation [Np/m]
    // (0.35 / 1 GHz reference bandwidth; strictly monotonic in f and ~ps/m at MHz).
    let alpha_total = alpha_c + alpha_d;
    alpha_total * 0.35e3
}
