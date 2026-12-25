//! Nonlinear sub-step operator for the KZK equation.
//!
//! # KZK Nonlinear Term
//!
//! The nonlinear sub-problem within the Strang-split KZK solver is:
//!
//! ```text
//! ∂p/∂z = (β / (ρ₀c₀³)) · p · ∂p/∂τ
//! ```
//!
//! where β = 1 + B/(2A) is the nonlinearity coefficient.  This is the
//! one-dimensional Burgers equation without diffusion, in retarded time.
//!
//! # Complex-field convention
//!
//! The pressure array is stored as `Array3<Complex64>` to support the
//! complex-field parabolic diffraction operator (which maintains both
//! in-phase and quadrature components for correct phase accumulation over
//! many axial steps).  The nonlinear coupling `p · ∂p/∂τ` is a physical
//! quantity involving only the real (in-phase) pressure; the quadrature
//! (imaginary) component does not contribute to nonlinear self-interaction.
//!
//! Corrections `δp` are therefore computed from `Re[p]` and applied to
//! `Re[p]` only; `Im[p]` is left unchanged by this sub-step.
//!
//! # Memory
//!
//! The update of a waveform depends on that waveform alone, so each one is
//! differentiated into a scratch waveform and then updated in place.
//!
//! # References
//!
//! - Aanonsen SI et al. (1984). "Distortion and harmonic generation in the
//!   nearfield of a finite amplitude sound beam."
//!   J. Acoust. Soc. Am. 75(3), 749–768. DOI: 10.1121/1.390585
//! - Hamilton MF, Blackstock DT (1998). Nonlinear Acoustics. Academic Press.
//!   §4.2.1, eq. (4.2.3).

use super::spectral_helpers::wavenumber_vec;
use super::KZKConfig;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_math::fft::{fft_1d_complex_slice_inplace, ifft_1d_complex_slice_inplace, Complex64};
use leto::Array3;
use moirai_parallel::{for_each_chunk_mut_with_state, Adaptive};

/// Nonlinear operator for the KZK equation.
///
/// Encapsulates the quadratic pressure self-interaction term that drives
/// harmonic generation and shock formation.
#[derive(Debug)]
pub struct KzkNonlinearOperator {
    /// Nonlinearity coefficient β = 1 + B/(2A)  (dimensionless)
    beta: f64,
    /// Solver configuration (grid sizes, timestep, medium properties)
    config: KZKConfig,
    /// Angular frequency of each temporal bin (rad/s). The Nyquist bin is zero,
    /// so that the derivative of a real waveform is real.
    omega: Vec<f64>,
}

impl KzkNonlinearOperator {
    /// Construct the nonlinear operator from solver configuration.
    ///
    /// Computes β = 1 + B/(2A) from the medium ratio `b_over_a` stored in
    /// `config`.
    ///
    /// # Theorem (β definition)
    ///
    /// From the Taylor expansion of the equation of state
    ///   p = ρ₀c₀²(ρ'/ρ₀) + (B/A)/2 · ρ₀c₀²(ρ'/ρ₀)² + …
    /// the nonlinear term in the KZK equation carries the combined coefficient
    ///   β = 1 + B/(2A)
    ///
    /// Reference: Hamilton & Blackstock (1998) §2.3.2, eq. (2.3.10).
    #[must_use]
    pub fn new(config: &KZKConfig) -> Self {
        let mut omega = wavenumber_vec(config.nt, config.dt);
        if config.nt.is_multiple_of(2) {
            omega[config.nt / 2] = 0.0;
        }
        Self {
            beta: 1.0 + config.b_over_a / 2.0, // β = 1 + B/(2A)
            omega,
            config: config.clone(),
        }
    }

    /// Apply the nonlinear sub-step over one axial increment `step_size` (m).
    ///
    /// ## Algorithm
    ///
    /// Solves the isolated nonlinear sub-problem:
    ///
    /// ```text
    /// ∂p/∂z = (β / (ρ₀c₀³)) · p · ∂p/∂τ
    /// ```
    ///
    /// using explicit Euler in z with a central-difference stencil in retarded
    /// time τ:
    ///
    /// ```text
    /// δp[i,j,t] = (β·Δz / (ρ₀c₀³)) · p[i,j,t] · (∂p/∂τ)[i,j,t]
    /// ```
    ///
    /// where ∂p/∂τ is computed by **spectral differentiation** (FFT-based),
    /// which is exact for bandlimited periodic signals.  A central-difference
    /// approximation (∂p/∂τ ≈ (p[t+1]−p[t−1])/(2Δτ)) underestimates the
    /// derivative by the factor sin(ωΔτ)/(ωΔτ); at 8 samples/period this
    /// causes ~10% systematic error in harmonic generation.
    ///
    /// ## Spectral differentiation
    ///
    /// Two neighbouring waveforms `a` and `b` share one complex transform:
    ///
    /// 1. `w = Re[a] + i·Re[b]`, `W = FFT(w)`.
    /// 2. `W[k] ← iω[k]·W[k]`, with the Nyquist bin zero. The multiplier maps
    ///    real waveforms to real ones, so the two stay separate.
    /// 3. `w = IFFT(W)` holds `∂Re[a]/∂τ + i·∂Re[b]/∂τ`.
    ///
    /// Both derivatives are complete before either waveform changes, so the
    /// right-hand side is evaluated at the input state, as explicit Euler and
    /// Strang splitting require.
    ///
    /// ## References
    ///
    /// - Strang G (1968). SIAM J. Numer. Anal. 5(3), 506–517. DOI:10.1137/0705041
    /// - Aanonsen SI et al. (1984). J. Acoust. Soc. Am. 75(3), 749–768, §3 eq. (10).
    /// - Hamilton MF, Blackstock DT (1998). Nonlinear Acoustics §4.2.1 eq. (4.2.3).
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn apply(&mut self, pressure: &mut Array3<Complex64>, step_size: f64) {
        let nt = self.config.nt;
        assert_eq!(pressure.shape()[2], nt, "KZK nonlinear field samples");
        // β·Δz / (ρ₀c₀³)  [Pa⁻¹·s]
        let coeff = self.beta * step_size / (self.config.rho0 * self.config.c0.powi(3));
        let omega = &self.omega;
        let values = pressure
            .as_slice_mut()
            .expect("invariant: KZK nonlinear pressure is standard-layout");
        for_each_chunk_mut_with_state::<Adaptive, _, _, _, _>(
            values,
            2 * nt,
            || vec![Complex64::default(); nt],
            |w, pair| {
                let (first, second) = pair.split_at_mut(nt);
                for (w, p) in w.iter_mut().zip(&*first) {
                    *w = Complex64::new(p.re, 0.0);
                }
                for (w, p) in w.iter_mut().zip(&*second) {
                    w.im = p.re;
                }
                fft_1d_complex_slice_inplace(w);
                for (w, &omega) in w.iter_mut().zip(omega) {
                    *w = Complex64::new(-w.im * omega, w.re * omega);
                }
                ifft_1d_complex_slice_inplace(w);
                // Im[p] carries the quadrature component for diffraction and
                // does not take part in the nonlinear interaction.
                for (p, w) in first.iter_mut().zip(&*w) {
                    p.re += coeff * p.re * w.re;
                }
                for (p, w) in second.iter_mut().zip(&*w) {
                    p.re += coeff * p.re * w.im;
                }
            },
        );
    }

    /// Shock formation distance for a plane wave (m).
    ///
    /// ## Formula
    ///
    /// ```text
    /// z_shock = ρ₀c₀³ / (β · ω · p₀)
    /// ```
    ///
    /// where ω = 2πf is the angular frequency and p₀ is the source pressure
    /// amplitude.  This is the distance at which the initially sinusoidal
    /// waveform first develops an infinite gradient (Fubini solution,
    /// σ = z/z_shock = 1).
    ///
    /// ## Reference
    ///
    /// Hamilton MF, Blackstock DT (1998). Nonlinear Acoustics §4.3, eq. (4.3.5).
    #[must_use]
    pub fn shock_distance(&self, frequency: f64, amplitude: f64) -> f64 {
        let omega = TWO_PI * frequency;
        self.config.rho0 * self.config.c0.powi(3) / (self.beta * omega * amplitude)
    }

    /// Shock parameter σ at axial distance z (dimensionless).
    ///
    /// ## Formula
    ///
    /// ```text
    /// σ = z / z_shock = β · ω · p₀ · z / (ρ₀c₀³)
    /// ```
    ///
    /// For a lossless sinusoidal plane wave, shock formation occurs at σ = 1.
    /// The Fubini solution describes the waveform before shock formation.
    ///
    /// This is the local shock coordinate swept by
    /// `goldberg_shock_parameter_sweep` in the analytical wave module.
    /// Calls to the former `goldberg_number(z, frequency, amplitude)`
    /// can use `shock_parameter(z, frequency, amplitude)` for the same value.
    ///
    /// ## Reference
    ///
    /// Hamilton MF, Blackstock DT (1998). Nonlinear Acoustics §4.3;
    /// Aanonsen SI et al. (1984). J. Acoust. Soc. Am. 75(3), 749–768.
    #[must_use]
    pub fn shock_parameter(&self, z: f64, frequency: f64, amplitude: f64) -> f64 {
        z / self.shock_distance(frequency, amplitude)
    }

    /// Gol'dberg number Γ (dimensionless): the ratio of the absorption
    /// length to the shock formation distance.
    ///
    /// ## Formula
    ///
    /// ```text
    /// Γ = 1 / (α(f₀) · z_shock) = β · ω · p₀ / (ρ₀c₀³ · α(f₀))
    /// ```
    ///
    /// where α(f₀) is the small-signal attenuation at the source
    /// fundamental f₀ in Np/m, evaluated from this operator's power-law
    /// absorption configuration. The prefactor `config.alpha0` is in
    /// dB/(cm·MHz^y), where y is `config.alpha_power`.
    ///
    /// At Γ ≫ 1, nonlinear steepening dominates. At Γ ≲ 1, absorption
    /// can suppress shock formation. Γ is independent of observation
    /// distance z.
    ///
    /// Returns `f64::INFINITY` when absorption is disabled or the evaluated
    /// attenuation is zero. A nonpositive or nonfinite frequency, a negative
    /// or nonfinite amplitude, or an invalid absorption coefficient yields
    /// `f64::NAN`.
    ///
    /// ## Reference
    ///
    /// Gol'dberg ZA (1957). Akust. Zh. 3, 307; Hamilton MF, Blackstock DT
    /// (1998). Nonlinear Acoustics §§3.3, 4.3.
    #[must_use]
    pub fn goldberg_number(&self, frequency: f64, amplitude: f64) -> f64 {
        if !frequency.is_finite() || frequency <= 0.0 || !amplitude.is_finite() || amplitude < 0.0 {
            return f64::NAN;
        }
        if !self.config.include_absorption || self.config.alpha0 == 0.0 {
            return f64::INFINITY;
        }
        let alpha = kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m(
            self.config.alpha0,
            self.config.alpha_power,
            frequency,
        );
        if !alpha.is_finite() || alpha < 0.0 {
            return f64::NAN;
        }
        if alpha == 0.0 {
            return f64::INFINITY;
        }
        1.0 / (alpha * self.shock_distance(frequency, amplitude))
    }
}

#[cfg(test)]
mod tests;
