use kwavers_core::constants::fundamental::BOLTZMANN;
use std::f64::consts::PI;

/// Net gas transfer [molecules] over a compression-phase radius
/// segment (prototype Build 6 generalisation of the Bader 2019a
/// Eq. (4) thin-boundary-layer flux):
///
/// ```text
/// Δn = ∫ 4π·R(t)²·D·(C∞ − C_s(R(t))) / δ(t) dt,
/// δ(t) = √(π·D·t),   C_s(R) = C_0·P_g(R)/P_0,
/// P_g(R) = P_gM·(R_M/R)^(3γ),  P_gM = n·k_B·T/((4π/3)·R_M³)
/// ```
///
/// Signed: positive = net influx during compression, negative = net
/// outflux. The outflux is driven by `C_s ~ R^(−3γ)` and dominated by
/// the small-`R` state. `time` is measured from the **cycle start**
/// (the boundary layer grows from cycle start in the primary
/// formulation), and the samples should cover the compression phase
/// (`R` falling from `R_M`). This is a generalisation anchored to the
/// published flux form, not itself a published law — it was
/// investigated in the prototype because the published influx-only
/// law cannot close the formation gas budget; its verdict there was
/// that the outflux is real but closes only ~1.33× of the gap.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compression_phase_outflux(
    radius: &[f64],
    time: &[f64],
    diffusivity: f64,
    far_field_concentration: f64,
    saturation_concentration: f64,
    gas_content_molecules: f64,
    max_radius: f64,
    temperature: f64,
    polytropic_exponent: f64,
    ambient_pressure: f64,
) -> f64 {
    if radius.len() < 2
        || radius.len() != time.len()
        || diffusivity <= 0.0
        || max_radius <= 0.0
        || temperature <= 0.0
        || ambient_pressure <= 0.0
    {
        return 0.0;
    }
    let p_gm =
        gas_content_molecules * BOLTZMANN * temperature / ((4.0 / 3.0) * PI * max_radius.powi(3));
    let integrand: Vec<f64> = radius
        .iter()
        .zip(time.iter())
        .map(|(&r, &t)| {
            if r <= 0.0 || t <= 0.0 {
                return 0.0;
            }
            let p_g = p_gm * (max_radius / r).powf(3.0 * polytropic_exponent);
            let c_s = saturation_concentration * p_g / ambient_pressure;
            let delta = (PI * diffusivity * t).sqrt();
            4.0 * PI * r * r * diffusivity * (far_field_concentration - c_s) / delta
        })
        .collect();
    let mut integral = 0.0;
    for i in 1..integrand.len() {
        integral += 0.5 * (integrand[i - 1] + integrand[i]) * (time[i] - time[i - 1]);
    }
    integral
}

