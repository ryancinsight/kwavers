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

/// Historical numerical estimate retained for reproducibility only (#1318).
/// The conductor term has dimensions Ω·s/m² and the dielectric term
/// lacks frequency dependence. Do not interpret this result as ps/m.
/// A physical replacement requires a specified edge spectrum, length and
/// transmission-line model. This function is excluded from typed predictions.
#[must_use]
pub fn risetime_degradation_ps_per_m(
    w: f64,
    h: f64,
    er: f64,
    tan_delta: f64,
    freq_hz: f64,
    copper_oz: f64,
) -> f64 {
    use std::f64::consts::PI;
    let eeff = crate::physics::si::impedance::microstrip_eeff(w, h, er);
    let c = 2.998e8;
    // Skin-effect term: Rs·P/(A·c·√eeff) in ps/m.
    // Surface resistance Rs = sqrt(π·f·µ₀·ρ); P/A ~ 2/w (perimeter/area for a rectangular trace).
    let rho_cu = crate::ssot::COPPER_RESISTIVITY;
    let mu0 = 1.256_637_062e-6_f64;
    let t_cu = crate::physics::ampacity::copper_thickness_m(copper_oz); // foil thickness in metres
    let rs = (PI * freq_hz * mu0 * rho_cu).sqrt();
    // Use normalised width for perimeter-to-area ratio; w and h in same unit (cancel).
    let pa_ratio = 2.0 / (w * t_cu / h); // rough P/A normalised by h
    let tau_skin = rs * pa_ratio / (c * eeff.sqrt());
    // Dielectric loss term: tan_δ · √eeff / (c · ln10/10) — semi-empirical.
    let tau_diel = tan_delta * eeff.sqrt() / (c * 10.0_f64.ln() / 10.0);
    (tau_skin + tau_diel) * 1.0e12 // ps/m
}
