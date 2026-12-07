//! Church (1988) microstreaming correction to rectified diffusion.
//!
//! # Mathematical specification
//!
//! The Eller–Flynn growth-rate equation (see [`super`]) contains a
//! transient ("decay") term with the Epstein–Plesset kernel
//! `R₀/√(πDt)`: the molar flux is the quasi-steady flux composed with
//! the factor
//!
//! ```text
//!   E(t) = 1 + R₀/√(π D t)
//! ```
//!
//! (Eller & Flynn 1965, as restated e.g. in *Top. Curr. Chem.* 374:56
//! (2016), eqs. (11)–(12); the kernel is the `t → 0` transient of the
//! Epstein–Plesset flux and decays to the steady limit `E → 1`).
//!
//! Church (1988) reinterpreted the time in that term: `t` is a
//! **decay time** — "the time required for the gas concentration in
//! the liquid contacting the bubble to rise (or fall) from its initial
//! to its final value. In the absence of microstreaming, `t` is the
//! duration of sonification. In the presence of microstreaming, `t`
//! may be calculated from the streaming velocity and the bubble
//! radius" (Church 1988, abstract). Microstreaming continually
//! renews the liquid at the wall, so the concentration there reaches
//! its final value on the streaming turnover time and the decay term
//! stops decaying. The only time constructible from the streaming
//! velocity `U_s` and the radius is the turnover time `R₀/U_s`, so
//! this implementation takes
//!
//! ```text
//!   t_d = t_elapsed                        (no streaming)
//!   t_d = min(t_elapsed, R₀/U_s)           (streaming at U_s)
//! ```
//!
//! and returns the Eller–Flynn flux of [`super`] composed with
//! `E(t_d)`. The factor is applied uniformly to the growth and
//! dissolution parts: Church's equation is written for the total
//! rate, and the distinction through the cycle-averaged radius
//! `⟨R/R₀⟩ = 1 + Kε²` is `O(ε²)` (≈ 0.3 % at the Eller benchmark) and
//! is neglected, as stated here.
//!
//! # Provenance and verification status
//!
//! - **Sourced (primary, abstract):** the decay-time reinterpretation
//!   and the prescription that with streaming the decay time follows
//!   from the streaming velocity and the bubble radius.
//! - **Sourced (secondary):** the kernel `R₀/√(πDt)` multiplying the
//!   Eller–Flynn driving bracket (review restatement above; also the
//!   parent module's specification note).
//! - **Not verified:** Church's printed growth equation and his
//!   streaming-velocity closure are behind the JASA paywall and were
//!   not sighted. The order-unity constant in `t_d = R₀/U_s` and any
//!   prefactor Church attaches to the kernel are therefore **not**
//!   reproduced here; `U_s` is an explicit physical input to this
//!   component, to be supplied by the caller's flow model (e.g. a
//!   Nyborg/Longuet-Higgins streaming estimate), never fitted here.
//!   Church reported "reasonable agreement" with the measurements of
//!   Eller (1969) and Gould (1974) in the low-kHz range (abstract);
//!   Smith & Wang (2022, §1) summarise his 1988 companion-paper
//!   results as agreeing with Eller below ≈ 35 µm and underpredicting
//!   above.
//!
//! # Validity regime
//!
//! Inherits the Eller–Flynn regime of [`super`]
//! (`P_ac/P₀ ≤ `[`super::RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO`],
//! `ε << 1`). The decay factor is a *short-time / renewed-layer*
//! correction: at elapsed times long compared with `R₀²/(πD)` the
//! unstreamed factor tends to 1 and this component reduces to the
//! steady law. A nonzero streaming velocity is meaningful only while
//! the bubble keeps oscillating (the streaming is oscillation-driven).
//!
//! # References
//! - Church, C. C. (1988). "A method to account for acoustic
//!   microstreaming when predicting bubble growth rates produced by
//!   rectified diffusion". *J. Acoust. Soc. Am.*, 84(5), 1758–1764.
//!   doi:10.1121/1.397192.
//! - Church, C. C. (1988). "Prediction of rectified diffusion during
//!   nonlinear bubble pulsations at biomedical frequencies".
//!   *J. Acoust. Soc. Am.*, 83(6), 2210–2217. doi:10.1121/1.396349.
//! - Eller, A. I., & Flynn, H. G. (1965). "Rectified diffusion during
//!   nonlinear pulsations of cavitation bubbles". *J. Acoust. Soc.
//!   Am.*, 37(3), 493–503.

use super::{rectified_diffusion_terms, RectifiedDiffusionTerms};
use kwavers_core::error::{KwaversError, KwaversResult, PhysicsError};

/// Decay time \[s\] of the Eller–Flynn transient term under Church's
/// (1988) reinterpretation.
///
/// `elapsed_time` is the duration of sonification \[s\].
/// `streaming_velocity` is the microstreaming velocity at the bubble
/// wall [m/s]: `None` (or a non-positive value) means no streaming,
/// and the decay time is the elapsed time itself. With streaming,
/// the decay time saturates at the turnover time `radius /
/// streaming_velocity` once the elapsed time exceeds it.
///
/// Degenerate inputs (non-positive radius or elapsed time) return
/// the elapsed time unchanged; use
/// [`rectified_diffusion_rate_microstreaming_checked`] for guarded
/// evaluation.
#[must_use]
pub fn church_decay_time(
    radius: f64,                     // [m]
    elapsed_time: f64,               // [s]
    streaming_velocity: Option<f64>, // [m/s]
) -> f64 {
    if radius <= 0.0 || elapsed_time <= 0.0 {
        return elapsed_time;
    }
    match streaming_velocity {
        Some(u) if u > 0.0 => elapsed_time.min(radius / u),
        _ => elapsed_time,
    }
}

/// Eller–Flynn decay factor `1 + R₀/√(π D t_d)` \[dimensionless\].
///
/// `t_d` is a decay time \[s\] as returned by [`church_decay_time`].
/// Returns 1 (the steady limit) for degenerate inputs
/// (non-positive radius, diffusivity, or decay time).
#[must_use]
pub fn eller_flynn_decay_factor(
    radius: f64,      // [m]
    diffusivity: f64, // [m²/s]
    decay_time: f64,  // [s]
) -> f64 {
    if radius <= 0.0 || diffusivity <= 0.0 || decay_time <= 0.0 {
        return 1.0;
    }
    1.0 + radius / (std::f64::consts::PI * diffusivity * decay_time).sqrt()
}

/// Rectified-diffusion terms with the Church (1988) microstreaming
/// decay factor applied (see the module docs).
///
/// The arguments of [`super::rectified_diffusion_terms`] are
/// supplemented by `elapsed_time` (duration of sonification \[s\]) and
/// `streaming_velocity` (microstreaming velocity at the wall [m/s];
/// `None` = no streaming). `acoustic_pressure` is the pressure
/// **amplitude** `P_ac`, as in the parent law — not an instantaneous
/// pressure. The returned decomposition multiplies both the growth
/// and dissolution fluxes of the steady law by the same decay
/// factor; `epsilon`, `kappa`, and `damping_total` are the steady
/// law's values, unchanged.
#[must_use]
pub fn rectified_diffusion_terms_microstreaming(
    radius: f64,                     // [m]
    ambient_pressure: f64,           // [Pa]
    acoustic_pressure: f64,          // [Pa] amplitude
    frequency: f64,                  // [Hz]
    diffusivity: f64,                // [m²/s]
    concentration: f64,              // [mol/m³]
    elapsed_time: f64,               // [s]
    streaming_velocity: Option<f64>, // [m/s]
) -> RectifiedDiffusionTerms {
    let terms = rectified_diffusion_terms(
        radius,
        ambient_pressure,
        acoustic_pressure,
        frequency,
        diffusivity,
        concentration,
    );
    let t_d = church_decay_time(radius, elapsed_time, streaming_velocity);
    let factor = eller_flynn_decay_factor(radius, diffusivity, t_d);
    RectifiedDiffusionTerms {
        net_flux: terms.net_flux * factor,
        growth_flux: terms.growth_flux * factor,
        dissolution_flux: terms.dissolution_flux * factor,
        ..terms
    }
}

/// Net molar flux [mol/s] with the Church (1988) microstreaming
/// decay factor; see [`rectified_diffusion_terms_microstreaming`].
#[must_use]
pub fn rectified_diffusion_rate_microstreaming(
    radius: f64,                     // [m]
    ambient_pressure: f64,           // [Pa]
    acoustic_pressure: f64,          // [Pa] amplitude
    frequency: f64,                  // [Hz]
    diffusivity: f64,                // [m²/s]
    concentration: f64,              // [mol/m³]
    elapsed_time: f64,               // [s]
    streaming_velocity: Option<f64>, // [m/s]
) -> f64 {
    rectified_diffusion_terms_microstreaming(
        radius,
        ambient_pressure,
        acoustic_pressure,
        frequency,
        diffusivity,
        concentration,
        elapsed_time,
        streaming_velocity,
    )
    .net_flux
}

/// Checked form of [`rectified_diffusion_rate_microstreaming`]:
/// same flux [mol/s], but rejects inputs outside the composed law's
/// domain instead of silently extrapolating.
///
/// # Errors
/// - [`KwaversError::Physics`] when `ambient_pressure` is not
///   positive or `acoustic_pressure / ambient_pressure` exceeds
///   [`super::RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO`] (the parent
///   law's small-amplitude guard), when `elapsed_time` is not
///   positive (the decay factor is singular at switch-on), or when a
///   supplied `streaming_velocity` is negative or non-finite. NaN is
///   rejected by explicit disjuncts, as in the parent law's checked
///   variant.
pub fn rectified_diffusion_rate_microstreaming_checked(
    radius: f64,                     // [m]
    ambient_pressure: f64,           // [Pa]
    acoustic_pressure: f64,          // [Pa] amplitude
    frequency: f64,                  // [Hz]
    diffusivity: f64,                // [m²/s]
    concentration: f64,              // [mol/m³]
    elapsed_time: f64,               // [s]
    streaming_velocity: Option<f64>, // [m/s]
) -> KwaversResult<f64> {
    if ambient_pressure <= 0.0 || ambient_pressure.is_nan() {
        return Err(KwaversError::Physics(PhysicsError::InvalidParameter {
            parameter: "ambient_pressure".to_owned(),
            value: ambient_pressure,
            reason: "Ambient pressure must be positive for the pressure ratio to be defined"
                .to_owned(),
        }));
    }
    let pressure_ratio = acoustic_pressure / ambient_pressure;
    if pressure_ratio > super::RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO || pressure_ratio.is_nan() {
        return Err(KwaversError::Physics(PhysicsError::InvalidParameter {
            parameter: "acoustic_pressure / ambient_pressure".to_owned(),
            value: pressure_ratio,
            reason: format!(
                "Eller-Flynn rectified-diffusion law is valid only for P_ac/P0 <= {} (small-amplitude oscillation); got {pressure_ratio:.1}",
                super::RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO
            ),
        }));
    }
    if elapsed_time <= 0.0 || elapsed_time.is_nan() {
        return Err(KwaversError::Physics(PhysicsError::InvalidParameter {
            parameter: "elapsed_time".to_owned(),
            value: elapsed_time,
            reason: "Decay factor is singular at switch-on; elapsed time must be positive"
                .to_owned(),
        }));
    }
    if let Some(u) = streaming_velocity {
        if u < 0.0 || !u.is_finite() {
            return Err(KwaversError::Physics(PhysicsError::InvalidParameter {
                parameter: "streaming_velocity".to_owned(),
                value: u,
                reason: "Streaming velocity must be finite and non-negative".to_owned(),
            }));
        }
    }
    Ok(rectified_diffusion_rate_microstreaming(
        radius,
        ambient_pressure,
        acoustic_pressure,
        frequency,
        diffusivity,
        concentration,
        elapsed_time,
        streaming_velocity,
    ))
}
