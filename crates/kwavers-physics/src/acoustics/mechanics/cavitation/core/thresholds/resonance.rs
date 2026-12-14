//! Resonant nucleus radius from the article's resonance relation, which
//! places the Blake curve on the frequency axis (Petrov et al. 2026, Eq. (2)).

/// Resonant nucleus radius $R_r$ for frequency `frequency_hz` [\Hz], from the
/// article's resonance relation (Petrov et al. 2026, Eq. (2)):
///
/// ```text
/// f = (1/(2πR_r)) · √[ (3κ/ρ) · (P₀ + 2σ/R_r) ]
/// ```
///
/// (As printed, the bracket contains only $P_0 + 2\sigma/R_r$.) $f$ is
/// strictly decreasing in $R_r$; the equation is solved by bisection on
/// $\ln R_r$ over [1 nm, 10 m]. The article's Blake curve (its Fig. 2,
/// curve 2) is [`blake_threshold`](super::blake_threshold) evaluated at this radius with vapour
/// pressure neglected: $P_B(R_r(f))$ rises from ≈ $P_0$ at 1 kHz by < 10 %
/// to 1 MHz, with $R_r$ = 3.2 mm at 1 kHz and 3.8 µm at 1 MHz.
///
/// Returns `f64::INFINITY` for non-physical inputs or a frequency outside
/// the bracketed range, following this module's guard convention.
#[must_use]
pub fn resonant_radius_for_frequency(
    frequency_hz: f64,     // [Hz]
    ambient_pressure: f64, // [Pa]
    surface_tension: f64,  // [N/m]
    density: f64,          // [kg/m³]
    polytropic_index: f64, // [-]
) -> f64 {
    use std::f64::consts::PI;
    if frequency_hz <= 0.0
        || frequency_hz.is_nan()
        || ambient_pressure <= 0.0
        || ambient_pressure.is_nan()
        || surface_tension < 0.0
        || surface_tension.is_nan()
        || density <= 0.0
        || density.is_nan()
        || polytropic_index <= 0.0
        || polytropic_index.is_nan()
    {
        return f64::INFINITY;
    }
    let freq_of = |r: f64| -> f64 {
        (1.0 / (2.0 * PI * r))
            * ((3.0 * polytropic_index / density) * (ambient_pressure + 2.0 * surface_tension / r))
                .sqrt()
    };
    let (mut lo, mut hi) = (1.0e-9_f64.ln(), 10.0_f64.ln());
    if frequency_hz > freq_of(lo.exp()) || frequency_hz < freq_of(hi.exp()) {
        return f64::INFINITY;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if freq_of(mid.exp()) > frequency_hz {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).exp()
}
