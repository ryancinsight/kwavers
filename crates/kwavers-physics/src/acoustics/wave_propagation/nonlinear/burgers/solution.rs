//! Fubini-Blackstock analytical Burgers solution.

use crate::acoustics::wave_propagation::nonlinear::NonlinearParameters;
use crate::analytical::wave::fubini_harmonic_amplitude;
use kwavers_core::constants::numerical::TWO_PI;

/// Fundamental pressure amplitude from the Fubini-Blackstock solution with
/// independent thermoviscous attenuation applied to the fundamental.
///
/// ```text
/// z_shock = rho0 c0^3 / (beta omega P0)
/// sigma = z / z_shock
/// P1(z) = P0 B1(sigma) exp(-alpha(f0) z)
/// ```
/// `B1` is [`fubini_harmonic_amplitude`]: the Fubini series before the shock
/// and Blackstock's (1966) exact lossless continuation after it.
#[must_use]
pub fn burgers_equation(
    initial_pressure: f64,
    frequency: f64,
    distance: f64,
    params: &NonlinearParameters,
) -> f64 {
    let omega = TWO_PI * frequency;
    let z_shock =
        params.density * params.sound_speed.powi(3) / (params.beta * omega * initial_pressure);
    let sigma = distance / z_shock;
    let b1 = fubini_harmonic_amplitude(1, sigma);
    let alpha = params.attenuation_at_frequency(frequency);

    initial_pressure * b1 * (-alpha * distance).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #1843: one harmonic-amplitude function for every σ. Past the shock
    /// the old local copy glued the Fay sawtooth 2/(n(1+σ)) onto the Fubini
    /// series, jumping B1 from 2·J1(1) ≈ 0.880 to 1 at σ = 1. Blackstock's
    /// (1966) exact solution is continuous there and reads B1(2) ≈ 0.647.
    #[test]
    fn burgers_fundamental_is_continuous_through_the_shock() {
        let params = NonlinearParameters {
            attenuation_coeff: 0.0,
            ..NonlinearParameters::water()
        };
        let (p0, f) = (1.0e6, 1.0e6);
        let x_bar = params.density * params.sound_speed.powi(3) / (params.beta * TWO_PI * f * p0);
        let b1 = |sigma: f64| burgers_equation(p0, f, sigma * x_bar, &params) / p0;
        assert!((b1(1.0 - 1e-9) - b1(1.0 + 1e-9)).abs() < 1e-6);
        assert!((b1(1.0) - 0.880_101).abs() < 1e-6, "B1(1) = {}", b1(1.0));
        assert!((b1(2.0) - 0.647_185).abs() < 1e-5, "B1(2) = {}", b1(2.0));
    }
}
