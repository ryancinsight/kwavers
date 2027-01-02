//! Diffusion noise schedules for the DDRM sampler.
//!
//! A schedule fixes the forward (noising) process of the DDPM prior. In
//! the variance-preserving form used by Ho et al. and by the pretrained
//! model of Zhang et al. (arXiv:2612.24563, §5.1),
//!
//! ```text
//! x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε,   ε ~ N(0, I),
//! ```
//!
//! with `ᾱ_t = Π_{s≤t} (1 − β_s)`. DDRM (Kawar et al., arXiv:2201.11793)
//! is stated in the variance-exploding form `x̃_t = x_0 + σ_t · ε`; the two
//! are related by `x̃_t = x_t / √ᾱ_t` with
//!
//! ```text
//! σ_t = √((1 − ᾱ_t) / ᾱ_t),
//! ```
//!
//! which is the noise level this module exposes alongside `ᾱ_t`.
//!
//! Schedule variants are *types* implementing [`NoiseSchedule`]
//! (monomorphized static dispatch, no runtime enum in the sampling loop),
//! per the atlas variant-selection convention.

use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};

/// A DDPM noise schedule: cumulative signal retention `ᾱ_t` and the
/// equivalent variance-exploding noise levels `σ_t` over a fixed set of
/// timesteps `t ∈ [0, T)`.
pub trait NoiseSchedule {
    /// Number of timesteps `T` in the full schedule.
    fn timesteps(&self) -> usize;

    /// Cumulative signal retention `ᾱ_t = Π_{s≤t} (1 − β_s)`.
    fn alpha_bar(&self, timestep: usize) -> f64;

    /// Variance-exploding noise level `σ_t = √((1 − ᾱ_t) / ᾱ_t)`: the
    /// noise magnitude of `x_t / √ᾱ_t` around `x_0`.
    fn sigma(&self, timestep: usize) -> f64 {
        let abar = self.alpha_bar(timestep);
        ((1.0 - abar) / abar).sqrt()
    }

    /// DDIM-style step control: a decreasing subsequence of `num_steps`
    /// timesteps from the noisiest (`T − 1`) down to `0`, both endpoints
    /// included, uniformly spaced in `t` (the "uniform" discretisation of
    /// Song et al., DDIM, §3.2). The sampler evaluates the noise-prediction
    /// network once per subsequence element and takes a final transition
    /// from `t = 0` to `σ = 0`.
    ///
    /// # Errors
    ///
    /// Returns a validation error unless `2 ≤ num_steps ≤ T`.
    fn timestep_subsequence(&self, num_steps: usize) -> KwaversResult<Vec<usize>> {
        let total = self.timesteps();
        if num_steps < 2 || num_steps > total {
            return Err(KwaversError::Validation(
                ValidationError::InvalidParameter {
                    parameter: "num_steps".to_owned(),
                    reason: format!(
                        "DDIM subsequence needs 2 <= num_steps <= {total}, got {num_steps}"
                    ),
                },
            ));
        }
        let denom = (num_steps - 1) as f64;
        let taus = (0..num_steps)
            .map(|j| {
                let frac = (num_steps - 1 - j) as f64 / denom;
                (frac * (total - 1) as f64).round() as usize
            })
            .collect();
        Ok(taus)
    }
}

/// Linear-`β` schedule: `β_t` interpolates linearly between two endpoints
/// over `T` timesteps (Ho et al., DDPM, §3 / Table 1 of the schedule
/// literature). This is the schedule of the pretrained ImageNet DDPM that
/// Zhang et al. condition on (linear schedule, 1000 timesteps, §5.1).
#[derive(Debug, Clone)]
pub struct LinearSchedule {
    alpha_bar: Vec<f64>,
}

impl LinearSchedule {
    /// Build a linear schedule from `beta_start` at `t = 0` to `beta_end`
    /// at `t = T − 1`.
    ///
    /// # Errors
    ///
    /// Returns a validation error unless `T ≥ 2` and
    /// `0 < beta_start ≤ beta_end < 1`.
    pub fn new(beta_start: f64, beta_end: f64, timesteps: usize) -> KwaversResult<Self> {
        if timesteps < 2 {
            return Err(KwaversError::Validation(
                ValidationError::InvalidParameter {
                    parameter: "timesteps".to_owned(),
                    reason: format!("noise schedule needs at least 2 timesteps, got {timesteps}"),
                },
            ));
        }
        if !(0.0 < beta_start && beta_start <= beta_end && beta_end < 1.0) {
            return Err(KwaversError::Validation(
                ValidationError::InvalidParameter {
                    parameter: "beta".to_owned(),
                    reason: format!(
                        "linear schedule needs 0 < beta_start <= beta_end < 1, \
                     got beta_start={beta_start}, beta_end={beta_end}"
                    ),
                },
            ));
        }
        Ok(Self::from_linear_betas(beta_start, beta_end, timesteps))
    }

    /// Unchecked constructor: the caller guarantees the [`Self::new`]
    /// constraints hold.
    fn from_linear_betas(beta_start: f64, beta_end: f64, timesteps: usize) -> Self {
        let mut alpha_bar = Vec::with_capacity(timesteps);
        let mut acc = 1.0_f64;
        for t in 0..timesteps {
            let frac = t as f64 / (timesteps - 1) as f64;
            let beta = beta_start + frac * (beta_end - beta_start);
            acc *= 1.0 - beta;
            alpha_bar.push(acc);
        }
        Self { alpha_bar }
    }

    /// The canonical DDPM schedule: `β` linear from `1e-4` to `0.02`,
    /// `T = 1000` (Ho et al. 2020). This is the schedule of the
    /// pretrained model used by Zhang et al. (§5.1).
    #[must_use]
    pub fn ddpm() -> Self {
        Self::from_linear_betas(1e-4, 0.02, 1000)
    }
}

impl NoiseSchedule for LinearSchedule {
    fn timesteps(&self) -> usize {
        self.alpha_bar.len()
    }

    fn alpha_bar(&self, timestep: usize) -> f64 {
        self.alpha_bar[timestep]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddpm_alpha_bar_endpoints() {
        let s = LinearSchedule::ddpm();
        assert_eq!(s.timesteps(), 1000);
        // ᾱ_0 = 1 − β_0 = 1 − 1e-4.
        assert!((s.alpha_bar(0) - 0.9999).abs() < 1e-12);
        // ᾱ_{T−1} for the linear 1e-4→0.02 schedule is ≈ 4e-5.
        let last = s.alpha_bar(999);
        assert!(last > 1e-6 && last < 1e-3, "alpha_bar(999) = {last}");
    }

    #[test]
    fn sigma_is_the_ve_noise_level() {
        let s = LinearSchedule::ddpm();
        for t in [0_usize, 1, 250, 500, 998, 999] {
            let abar = s.alpha_bar(t);
            let expect = ((1.0 - abar) / abar).sqrt();
            assert!((s.sigma(t) - expect).abs() < 1e-12);
        }
        assert!(s.sigma(0) < 0.011);
        assert!(s.sigma(999) > 50.0);
    }

    #[test]
    fn subsequence_endpoints_and_stride() {
        let s = LinearSchedule::ddpm();
        let taus = s.timestep_subsequence(50).expect("subsequence");
        assert_eq!(taus.len(), 50);
        assert_eq!(taus[0], 999);
        assert_eq!(taus[49], 0);
        assert!(taus.windows(2).all(|w| w[0] > w[1]));
        // Uniform stride over 999/49 ≈ 20.4 steps.
        let strides: Vec<usize> = taus.windows(2).map(|w| w[0] - w[1]).collect();
        assert!(strides.iter().all(|&d| d == 20 || d == 21));
        assert!(s.timestep_subsequence(1).is_err());
        assert!(s.timestep_subsequence(1001).is_err());
        assert_eq!(s.timestep_subsequence(2).expect("two steps"), vec![999, 0]);
    }

    #[test]
    fn invalid_schedule_parameters_are_refused() {
        assert!(LinearSchedule::new(0.0, 0.02, 1000).is_err());
        assert!(LinearSchedule::new(0.02, 0.01, 1000).is_err());
        assert!(LinearSchedule::new(1e-4, 1.0, 1000).is_err());
        assert!(LinearSchedule::new(1e-4, 0.02, 1).is_err());
    }
}
