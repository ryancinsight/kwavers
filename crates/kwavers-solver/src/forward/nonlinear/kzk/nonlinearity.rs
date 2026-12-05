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
//! # Pre-allocated scratch buffer
//!
//! `delta` (nx × ny × nt, f64) is allocated once in `KzkNonlinearOperator::new`
//! and reused across every call to `apply`, eliminating a 128 × 128 × nt × 8 =
//! 131 MB heap allocation per z-step.  The per-(i,j) spectral work buffer `w`
//! is created per scheduled slab (one `nt × 16`-byte allocation per slab, not
//! per spatial point), so no shared `w_scratch` field is needed.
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
use apollo::{fft_1d_complex_inplace, ifft_1d_complex_inplace, Complex64 as ApolloComplex64};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_math::fft::Complex64;
use leto::Array1 as LetoArray1;
use leto::Array3;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

/// Nonlinear operator for the KZK equation.
///
/// Encapsulates the quadratic pressure self-interaction term that drives
/// harmonic generation and shock formation.
///
/// `delta` is pre-allocated at construction and reused on every `apply` call
/// to eliminate 131 MB of heap allocation per z-step.  Per-thread spectral
/// work buffers `w` are allocated inside the Moirai closure (one `nt × 16`-byte
/// buffer per scheduled slab), giving race-free parallel execution without a shared
/// mutable field.
#[derive(Debug)]
pub struct KzkNonlinearOperator {
    /// Nonlinearity coefficient β = 1 + B/(2A)  (dimensionless)
    beta: f64,
    /// Solver configuration (grid sizes, timestep, medium properties)
    config: KZKConfig,
    /// Pre-allocated update buffer δp[i,j,t], shape (nx, ny, nt).
    ///
    /// Sized at construction to match the pressure array dimensions;
    /// `fill(0.0)` is called at the start of each `apply` invocation.
    /// Holding it here eliminates a 131 MB allocation per z-step.
    delta: Array3<f64>,
}

impl KzkNonlinearOperator {
    /// Construct the nonlinear operator from solver configuration.
    ///
    /// Computes β = 1 + B/(2A) from the medium ratio `b_over_a` stored in
    /// `config` and pre-allocates the two scratch buffers.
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
        let delta = Array3::<f64>::zeros((config.nx, config.ny, config.nt));
        Self {
            beta: 1.0 + config.b_over_a / 2.0, // β = 1 + B/(2A)
            delta,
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
    /// ## Spectral differentiation algorithm
    ///
    /// For each spatial point (i,j):
    /// 1. Fill `w_scratch[t] = Re[pressure[i,j,t]]` as complex input.
    /// 2. Forward FFT: `W`K` = Σ_t w[t] e^{−2πikt/N}`.
    /// 3. Multiply: `W`K` ← W`K` · iω`K``, where
    ///    `ω`K` = 2πk/(NΔτ)` for `k ≤ N/2`, and `2π(k−N)/(NΔτ)` for `k > N/2`.
    ///    The Nyquist bin (`k=N/2` for even N) is set to zero to preserve
    ///    real-valued output.
    /// 4. Inverse FFT (with 1/N normalisation): `∂p/∂τ[t] = Re[IFFT(W)][t]`.
    ///
    /// All increments `δp` are accumulated into the pre-allocated buffer
    /// `self.delta` **before** being added back to `pressure`.  This ensures
    /// that the entire right-hand side is evaluated at the same z-level (the
    /// input state), satisfying the operator-isolation requirement of Strang
    /// splitting.
    ///
    /// ## Theorem (operator isolation)
    ///
    /// **Statement.** In Strang splitting, each sub-operator must evaluate its
    /// RHS at a consistent input state.  In-place central-difference updates
    /// violate this: at step `t=k`, the stencil references `p[k−1]` which has
    /// already been overwritten at `t=k−1`, introducing an O(Δz·Δτ) consistency
    /// error that accumulates over the propagation.
    ///
    /// **Fix.** Let `δp[i,j,t] = f(p[i,j,t], p[i,j,t±1])` for all (i,j,t)
    /// simultaneously, storing into a separate array `delta`.  Apply
    /// `pressure += delta` as a single vectorised pass after all RHS values
    /// are computed.  The RHS is then evaluated at the consistent input state
    /// for every grid point.
    ///
    /// **Proof of correctness.** Explicit Euler applied to
    ///   dp/dz = g(p) with g evaluated at pⁿ
    /// gives pⁿ⁺¹ = pⁿ + Δz·g(pⁿ).  Buffering enforces this invariant.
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
    pub fn apply(
        &mut self,
        pressure: &mut Array3<Complex64>,
        _pressure_prev: &Array3<Complex64>,
        step_size: f64,
    ) {
        let dt = self.config.dt;
        // Nonlinearity coefficient in SI: β / (ρ₀c₀³)  [Pa⁻¹·m⁻¹·s]
        let coeff = self.beta * step_size / (self.config.rho0 * self.config.c0.powi(3));

        // Spectral differentiation for ∂p/∂τ — exact for bandlimited periodic
        // signals; avoids the sin(ωΔτ)/(ωΔτ) attenuation of central differences.
        let nt = self.config.nt;
        let ny = self.config.ny;
        let slab_len = ny * nt;
        // Pre-compute the per-bin angular-frequency multiplier ω[k] = 2πk/(N·Δτ).
        // Using spectral_helpers::wavenumber_vec gives the positive-Nyquist convention;
        // the Nyquist bin is explicitly zeroed below to guarantee a real derivative.
        let mut omega_k_vec = wavenumber_vec(nt, dt);
        if nt.is_multiple_of(2) {
            omega_k_vec[nt / 2] = 0.0;
        }

        // Zero the pre-allocated delta buffer (replaces a 131 MB allocation per step).
        self.delta.fill(0.0);

        // Parallelise the (i,j) spatial loop using disjoint i-slabs.
        //
        // Theorem (operator isolation, parallel):
        //   Each i-slab of `pressure` and `delta` is disjoint. Parallel writes to
        //   `delta[i, j, t]` for different `i` values are race-free. The full
        //   delta is computed before any pressure update begins (see below), so
        //   the Strang-split invariant (RHS evaluated at consistent input state)
        //   is preserved even with parallel execution.
        //
        // Per-thread scratch `w` replaces the shared `self.w_scratch`;
        // one Array1 allocation of `nt × 16 bytes` per scheduled slab, not per (i,j).
        let pressure_values = pressure
            .as_slice()
            .expect("invariant: KZK nonlinear pressure is standard-layout");
        let delta_values = self
            .delta
            .as_slice_mut()
            .expect("invariant: KZK nonlinear delta is standard-layout");
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
            delta_values,
            slab_len,
            |i, delta_slab| {
                let mut w = LetoArray1::<ApolloComplex64>::zeros([nt]);
                let pressure_slab = &pressure_values[i * slab_len..(i + 1) * slab_len];
                for j in 0..ny {
                    let row_start = j * nt;
                    let pressure_row = &pressure_slab[row_start..row_start + nt];
                    let delta_row = &mut delta_slab[row_start..row_start + nt];

                    // Step 1: fill per-thread scratch with Re[p] as complex input.
                    for (w_t, p_t) in w.iter_mut().zip(pressure_row.iter()) {
                        *w_t = ApolloComplex64::new(p_t.re, 0.0);
                    }

                    // Step 2: forward FFT (no normalisation).
                    fft_1d_complex_inplace(&mut w);

                    // Step 3: multiply each bin by iω[k]; omega_k_vec is precomputed
                    // outside all loops, with Nyquist already zeroed.
                    for (k, w_k) in w.iter_mut().enumerate() {
                        let omega_k = omega_k_vec[k];
                        let (re, im) = (w_k.re, w_k.im);
                        *w_k = ApolloComplex64::new(-im * omega_k, re * omega_k);
                    }

                    // Step 4: inverse FFT (includes 1/N normalisation).
                    ifft_1d_complex_inplace(&mut w);

                    // Step 5: δp[j,t] = coeff · p[j,t] · (∂p/∂τ)[j,t]
                    for ((delta_t, p_t), w_t) in
                        delta_row.iter_mut().zip(pressure_row.iter()).zip(w.iter())
                    {
                        let dp_dt = w_t.re; // exact spectral derivative
                        *delta_t = coeff * p_t.re * dp_dt;
                    }
                }
            },
        );

        // Apply corrections to the real (physical) component only.
        // Im[p] carries the quadrature component for diffraction phase tracking
        // and does not participate in nonlinear self-coupling.
        // Parallelise the application pass over i-slabs as well.
        let pressure_values = pressure
            .as_slice_mut()
            .expect("invariant: KZK nonlinear pressure is standard-layout");
        let delta_values = self
            .delta
            .as_slice()
            .expect("invariant: KZK nonlinear delta is standard-layout");
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
            pressure_values,
            slab_len,
            |i, pressure_slab| {
                let delta_slab = &delta_values[i * slab_len..(i + 1) * slab_len];
                for (p, &delta) in pressure_slab.iter_mut().zip(delta_slab.iter()) {
                    p.re += delta;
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
