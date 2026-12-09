//! SPLAT — stateless power-law attenuation by a calibrated spatial
//! filter (Pinton 2026, arXiv:2612.01936, §4), beside
//! [`super::relaxation_fit`].
//!
//! # The mechanism, and what it replaces
//!
//! The relaxation path realizes `α(f) = α₀ f^y` with Maxwell memory
//! variables: one persistent full-grid field per arm, plus the
//! per-arm coefficient grids — the price of **causal (Kramers–
//! Krönig) dispersion**. SPLAT moves the loss out of the derivative
//! entirely: once per step the pressure is multiplied by a local,
//! symmetric (zero-phase) spatial filter,
//!
//! ```text
//!   p ← Ã·p + a₂(Lp) + a₄(L²p) + a_d2(L_d p)
//! ```
//!
//! with `L` the compact (2d+1)-point Laplacian and `L_d` the diagonal
//! Laplacian on the coordinate planes. The filter's per-step modal
//! gain is `G(θ) = Ã + a₂Λ + a₄Λ² + a_d2·Λ_d`, with `Λ`, `Λ_d` the
//! discrete symbols of `L`, `L_d`. Four coefficients **per material**,
//! zero per-cell state. The calibration below fits `G` to the target
//! per-step decay `T²`, `T(f) = exp(−α(f)·c·Δt)`, over the band.
//!
//! # The prices, stated as the paper states them (and enforced)
//!
//! * **No causal dispersion, by construction.** The filter is
//!   zero-phase; the phase velocity does not move with frequency.
//!   Soft tissue disperses ≈ 0.06% over an octave, cortical bone
//!   ≈ 2% — where the causal phase velocity across the band matters,
//!   use the relaxation formulation and its auxiliary state. That
//!   path is untouched and remains the dispersive option.
//! * **One octave only.** The calibration band must satisfy
//!   `f_max / f_min ≤ 2`; wider bands are refused at calibration
//!   (worst in-band error is 6.6% at 1.5 octaves, 13.3% at 2).
//! * **The {1, Λ} form is stable only to y ≈ 1.70** at a 3-ppw band
//!   top: its exact-edge `Ã` crosses 1 there (gain at zero
//!   frequency). [`calibrate_splat`] refuses a two-coefficient fit
//!   whose `Ã ≥ 1`; the constrained four-coefficient fit is the
//!   route for larger `y` (validated to y = 2).
//! * **`a₄` is regime-limited**: a positive `a₄` makes `G > 1` above
//!   the band once the band top is finer than 3.5 ppw, so the
//!   four-coefficient variant is refused there; inside its regime
//!   the fit constrains `G ∈ [0, 1]` over the whole Brillouin zone.
//!
//! # Grid dependence, in the type
//!
//! This is the first kwavers absorption component whose coefficients
//! depend on the grid: `Λ` is a function of `(Δx, Δt, dimension)`
//! through the wavenumbers the grid actually carries. That
//! dependence is carried explicitly by [`SplatCalibrationContext`] —
//! a calibration is only valid for the context it was computed in,
//! and the solver applies a filter only with the context it was
//! calibrated for.
//!
//! # Which symbol the fit targets
//!
//! The preprint's §4.4 says `Λ` is "evaluated at the numerical
//! wavenumber". The Stage 3 replication computed both readings: the
//! **physical** wavenumber `θ_j = (2π/ppw(f))·n_j` reproduces the
//! paper's Fig. D1(b) razor values (`Ã(y = 1.70)`, `Ã(y = 1.80)`) to
//! ~1e-6, while the dispersion-inverted numerical wavenumber misses
//! by ~1e-5 and puts the `Ã = 1` crossing outside the paper's
//! bracket. This module therefore evaluates `Λ` at the physical
//! wavenumber, as the paper's numbers do.
//!
//! # Variant selection
//!
//! Within SPLAT, selection is automated from the regime by
//! [`SplatVariant::Auto`]: the two-coefficient form when it is
//! stable and cheapest, the isotropized three-coefficient form as
//! the general default, the constrained four-coefficient form when
//! `y` exceeds the {1, Λ} ceiling. Selection between SPLAT and the
//! relaxation path is **not** automated: it turns on whether causal
//! dispersion is required, which is a modelling input the medium
//! description does not carry, not a regime parameter.

use kwavers_core::error::{KwaversError, KwaversResult};

/// Calibration band and grid context a SPLAT calibration is valid
/// for. Two calibrations computed under different contexts are
/// different filters; the context is part of the calibration's
/// identity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatCalibrationContext {
    /// Lower edge of the calibration band \[Hz\].
    pub band_min_hz: f64,
    /// Upper edge of the calibration band \[Hz\]; must satisfy
    /// `band_max_hz / band_min_hz ≤ 2` (one octave).
    pub band_max_hz: f64,
    /// Uniform grid spacing \[m\]. SPLAT's symbols assume one Δx on
    /// every axis; anisotropic grids are outside the regime.
    pub dx_m: f64,
    /// Time step \[s\] the filter is applied with, once per step.
    /// The target decay `T = exp(−α c Δt)` is per-step, so a
    /// calibration does not transfer to a different Δt.
    pub dt_s: f64,
    /// Spatial dimension (2 or 3) the symbols are evaluated in.
    pub dimension: usize,
}

impl SplatCalibrationContext {
    /// # Errors
    /// Rejects a band wider than one octave, non-positive or
    /// non-finite numerics, and a dimension other than 2 or 3.
    pub fn validate(&self) -> KwaversResult<()> {
        let ok = self.band_min_hz.is_finite()
            && self.band_max_hz.is_finite()
            && self.band_min_hz > 0.0
            && self.band_max_hz > self.band_min_hz
            && self.band_max_hz / self.band_min_hz <= 2.0
            && self.dx_m.is_finite()
            && self.dx_m > 0.0
            && self.dt_s.is_finite()
            && self.dt_s > 0.0
            && (self.dimension == 2 || self.dimension == 3);
        if ok {
            Ok(())
        } else {
            Err(KwaversError::InvalidInput(
                "SPLAT context requires 0 < band_min < band_max with \
                 band_max/band_min <= 2 (one octave), dx > 0, dt > 0, \
                 dimension 2 or 3"
                    .to_owned(),
            ))
        }
    }

    /// Points per wavelength the grid gives a wave of frequency `f`
    /// in a material of sound speed `c`.
    #[must_use]
    pub fn ppw_at(&self, sound_speed: f64, f: f64) -> f64 {
        sound_speed / (f * self.dx_m)
    }

    /// Local Courant ratio `r = c Δt / Δx` for sound speed `c`.
    #[must_use]
    pub fn courant_at(&self, sound_speed: f64) -> f64 {
        sound_speed * self.dt_s / self.dx_m
    }
}

/// One material's power law, in the medium crate's SI conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatMaterial {
    /// Sound speed `c` \[m/s\].
    pub sound_speed: f64,
    /// Power-law prefactor `α₀` \[Np/m at 1 MHz\]
    /// (`α(f) = α₀ · (f / 1 MHz)^y`).
    pub alpha0_np_per_m_at_1mhz: f64,
    /// Power-law exponent `y`.
    pub y: f64,
}

impl SplatMaterial {
    /// Absorption `α(f)` \[Np/m\].
    #[must_use]
    pub fn alpha_np_per_m(&self, f_hz: f64) -> f64 {
        self.alpha0_np_per_m_at_1mhz * (f_hz / 1.0e6).powf(self.y)
    }

    /// `−ln T(f) = α(f)·c·Δt`, the per-step log decay.
    fn minus_ln_t(&self, ctx: &SplatCalibrationContext, f_hz: f64) -> f64 {
        self.alpha_np_per_m(f_hz) * self.sound_speed * ctx.dt_s
    }
}

/// Which coefficient family a calibration uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplatVariant {
    /// `{1, Λ}` — exact two-point solve at the band edges (paper
    /// Eq. (26)). Cheapest; design-direction accuracy only, and
    /// stable only to `y ≈ 1.70` at a 3-ppw band top.
    TwoCoefficient,
    /// `{1, Λ, Λ_d}` — the diagonal term isotropizes the filter;
    /// worst band × angle error 0.84% (2D) / 1.14% (3D) at the
    /// paper's operating point, against 7.44% / 9.90% without it.
    ThreeCoefficient,
    /// `{1, Λ, Λ², Λ_d}` — worst-error fit over band × angle with
    /// `G ∈ [0, 1]` enforced over the whole Brillouin zone. The
    /// route for `y` above the {1, Λ} ceiling (validated to y = 2).
    FourCoefficient,
    /// Automated selection from the regime (see module docs):
    /// four-coefficient when the two-coefficient form is unstable at
    /// this `y`, three-coefficient otherwise.
    Auto,
}

/// A fitted SPLAT filter for one material under one context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatCoefficients {
    /// Constant term `Ã` (per-step gain at zero frequency).
    pub a_tilde: f64,
    /// Coefficient of `Λ`.
    pub a2: f64,
    /// Coefficient of `Λ²` (0 unless four-coefficient).
    pub a4: f64,
    /// Coefficient of `Λ_d` (0 for the two-coefficient form).
    pub a_d2: f64,
    /// The variant actually fitted (after `Auto` resolution).
    pub variant: SplatVariant,
    /// Worst relative `α` error over band × angle, scored on the
    /// calibration's own sampling after the fit.
    pub worst_in_band_rel_error: f64,
}

/// Discrete symbol `Λ(θ) = −4 Σ_j sin²(θ_j/2)` of the compact
/// Laplacian.
#[must_use]
pub fn splat_lambda(theta: &[f64]) -> f64 {
    -4.0 * theta.iter().map(|t| (t / 2.0).sin().powi(2)).sum::<f64>()
}

/// Discrete symbol `Λ_d(θ) = 4 Σ_{i<j} (cos θ_i cos θ_j − 1)` of the
/// diagonal Laplacian on the coordinate planes.
#[must_use]
pub fn splat_lambda_d(theta: &[f64]) -> f64 {
    let d = theta.len();
    let mut sum = 0.0;
    for i in 0..d {
        for j in i + 1..d {
            sum += theta[i].cos() * theta[j].cos() - 1.0;
        }
    }
    4.0 * sum
}

/// Per-step modal gain `G(θ)` of a fitted filter. The modal
/// amplitude multiplier per step is `sqrt(G)`.
#[must_use]
pub fn splat_gain(coeffs: &SplatCoefficients, theta: &[f64]) -> f64 {
    let lam = splat_lambda(theta);
    coeffs.a_tilde + coeffs.a2 * lam + coeffs.a4 * lam * lam + coeffs.a_d2 * splat_lambda_d(theta)
}

mod fit;
mod sample;

#[cfg(test)]
mod tests;

pub use fit::calibrate_splat;
pub use sample::{splat_two_coefficient_unchecked, splat_worst_in_band_error};
