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
/// `t_r_out ≈ √(t_r_in² + (τ_deg · L)²)`. The per-metre attenuation [Np/m] is decomposed into:
/// - Conductor (skin-effect) loss: `α_c = R' / (2·Z₀)` with `R' ≈ R_s / (w_m + t_cu)` and
///   surface resistance `R_s = √(π·f·μ₀·ρ)`.
/// - Dielectric loss: `α_d = π·f·√ε_eff·tan(δ) / c`.
///
/// Total attenuation is mapped to a linearized 10–90% rise-time degradation estimate [ps/m]
/// using the standard `0.35 / f_ref` rise-time/bandwidth product referenced to `f_ref = 1 GHz`
/// (`τ_deg = (0.35 / f_ref) · 10¹² · (α_c + α_d)`). At 2 MHz on FR4 (`w=0.3 mm`, `h=1.0 mm`,
/// `ε_r=4.3`, `tan δ=0.02`, 1 oz copper) this yields a few ps/m (and ~170 ps/m at 1 GHz).
///
/// Returns `0.0` when `freq_hz <= 0.0`. This is an empirical estimate for design guidance,
/// not a substitute for a 2.5D field solver.
///
/// - `w`, `h` — trace width and dielectric height. Ratio `w/h` feeds Hammerstad `Z₀`/`ε_eff`;
///   for the conductor resistance `R'`, `w` is interpreted as metres if `w ≤ 0.01` and
///   millimetres if `w > 0.01` (because copper thickness `t_cu` is in metres).
/// - `er`, `tan_delta` — dielectric constant and loss tangent (FR4: er=4.3, tan_δ≈0.02)
/// - `freq_hz` — operating frequency [Hz]
/// - `copper_oz` — copper weight [oz/ft²] for foil thickness and `R_s`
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

    /// Standard 10–90% rise-time to -3 dB bandwidth product for a single-pole response.
    const RISETIME_BW_PRODUCT: f64 = 0.35;
    /// Reference bandwidth [Hz] for linearizing Np/m attenuation into ps/m edge spread.
    const REF_BANDWIDTH_HZ: f64 = 1.0e9;
    /// Seconds-to-picoseconds conversion factor.
    const PS_PER_S: f64 = 1.0e12;

    if freq_hz <= 0.0 || !freq_hz.is_finite() {
        return 0.0;
    }

    let eeff = crate::physics::si::impedance::microstrip_eeff(w, h, er);
    let c = *SPEED_OF_LIGHT.as_base();
    let rho_cu = crate::physics::ampacity::ipc2221::COPPER_RESISTIVITY_OHM_M;
    let mu0 = *VACUUM_PERMEABILITY.as_base();
    let t_cu = crate::physics::ampacity::copper_thickness_m(copper_oz);
    let rs = (PI * freq_hz * mu0 * rho_cu).sqrt();
    // Interpret `w` as metres when <= 10 mm (e.g. 0.3e-3), else millimetres (e.g. 0.3).
    let w_m = if w > 1.0e-2 { w * 1.0e-3 } else { w };
    let z0 = crate::physics::si::impedance::microstrip_impedance(w, h, er).max(1.0);
    // Conductor attenuation [Np/m]: α_c = R' / (2·Z₀), R' ≈ R_s / (w_m + t_cu).
    let r_prime = rs / (w_m + t_cu).max(1.0e-12);
    let alpha_c = r_prime / (2.0 * z0);
    // Dielectric attenuation [Np/m]: α_d = π·f·√ε_eff·tan(δ) / c.
    let alpha_d = PI * freq_hz * eeff.sqrt() * tan_delta / c;
    let alpha_total = alpha_c + alpha_d;
    alpha_total * (RISETIME_BW_PRODUCT / REF_BANDWIDTH_HZ) * PS_PER_S
}
