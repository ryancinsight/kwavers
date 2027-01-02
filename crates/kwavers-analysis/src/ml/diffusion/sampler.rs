//! The DDRM posterior sampler (Kawar et al., arXiv:2201.11793).
//!
//! Given the observation model `y = H·x_0 + γ·z`, `z ~ N(0, I)`, DDRM
//! draws samples from (an approximation of) the posterior `p(x_0 | y)`
//! using a pretrained unconditional DDPM as the prior. Because `H` is
//! convolutional it is diagonal in the Fourier basis, and the whole
//! conditional update decouples into one scalar Gaussian update per
//! frequency bin (the "spectral" DDRM step). With `s` the bin's singular
//! value, `ν = γ / s` the noise level of the pseudo-inverse observation
//! `ȳ`, `σ_t`/`σ_{t−1}` the diffusion noise levels of the current and
//! next timesteps, and `x̂_0` the denoised estimate from the
//! ε-predictor, the step `x_t → x_{t−1}` in the spectral basis is
//! (Kawar et al., §3.2):
//!
//! ```text
//! s = 0:            x̄ ← N( x̂_0 + √(1−η²)·σ_{t−1}·(x̄_t − x̂_0)/σ_t ,  η²σ_{t−1}² )
//! σ_{t−1} < ν:      x̄ ← N( x̂_0 + √(1−η²)·σ_{t−1}·(ȳ − x̂_0)/ν ,      η²σ_{t−1}² )
//! σ_{t−1} ≥ ν:      x̄ ← N( (1−η_b)·x̂_0 + η_b·ȳ ,                     σ_{t−1}² − η_b²ν² )
//! ```
//!
//! The chain is initialised at the largest selected noise level from the
//! same variational family: measured bins start at
//! `N(ȳ, σ² − ν²)`, unmeasured bins at the prior `N(0, σ²)`
//! (Kawar et al., Alg. 1). The state is carried in the
//! variance-exploding coordinates `x̃_t = x_t/√ᾱ_t` (see
//! [`super::schedule`]); the ε-predictor always sees the
//! variance-preserving state `x_t`.
//!
//! Stochasticity enters through a real spatial white-noise field whose
//! unitary spectrum multiplies the per-bin standard deviations, so
//! Hermitian symmetry — and hence a real spatial state — is preserved
//! exactly, and the per-bin complex variance equals `std²` exactly.
//!
//! Defaults follow Kawar et al.: `η = 0.85`, `η_b = 1.0`. Zhang et al.
//! (arXiv:2612.24563, §5.2) run 50 sampling steps per restoration with
//! the observation level `γ ∈ {0.01, 0.03, 0.06}` supplied per problem.
//!
//! # Regime of validity
//!
//! Linear inverse problems with a convolutional (spatially invariant)
//! degradation, known Gaussian observation level `γ`, and a DDPM prior
//! whose ε-predictor matches the schedule. The sampler draws *one*
//! restoration per call; the sample-variance estimator of Zhang et al.
//! (their §3.3) draws many and is a separate component (kwavers #1837
//! family), as is the pretrained U-Net itself (kwavers #1833).

use apollo::Complex64;
use coeus_tensor::Tensor;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::degradation::{unitary_fft2, unitary_ifft2_real, ConvolutionalDegradation};
use super::predictor::EpsilonPredictor;
use super::schedule::NoiseSchedule;

/// Sampling configuration for [`DdrmSampler`].
#[derive(Debug, Clone, Copy)]
pub struct DdrmConfig {
    /// DDRM stochasticity `η ∈ [0, 1]`: fraction of each step's noise
    /// that is freshly drawn (`η = 0` recovers the deterministic
    /// DDIM-style update on unmeasured bins). Kawar et al. use `0.85`.
    pub eta: f64,
    /// Measurement-enforcement weight `η_b ∈ [0, 1]` on bins whose
    /// observation is less noisy than the target diffusion level.
    /// Kawar et al. use `1.0` (full enforcement).
    pub eta_b: f64,
    /// Number of DDIM-style steps (ε-predictor evaluations) per draw.
    /// Zhang et al. use 50.
    pub num_steps: usize,
    /// Seed for the sampler's Gaussian draws; a fixed seed makes a draw
    /// bit-reproducible.
    pub seed: u64,
}

impl Default for DdrmConfig {
    fn default() -> Self {
        Self {
            eta: 0.85,
            eta_b: 1.0,
            num_steps: 50,
            seed: 0,
        }
    }
}

impl DdrmConfig {
    fn validate(&self) -> KwaversResult<()> {
        for (name, v) in [("eta", self.eta), ("eta_b", self.eta_b)] {
            if !(0.0..=1.0).contains(&v) {
                return Err(KwaversError::Validation(
                    ValidationError::InvalidParameter {
                        parameter: name.to_owned(),
                        reason: format!("DDRM weight must lie in [0, 1], got {v}"),
                    },
                ));
            }
        }
        Ok(())
    }
}

/// DDRM posterior sampler over Coeus tensors, generic over the noise
/// schedule type (monomorphized; see [`super::schedule`]).
#[derive(Debug, Clone)]
pub struct DdrmSampler<S: NoiseSchedule> {
    schedule: S,
    config: DdrmConfig,
}

impl<S: NoiseSchedule> DdrmSampler<S> {
    /// Create a sampler with the given schedule and configuration.
    #[must_use]
    pub fn new(schedule: S, config: DdrmConfig) -> Self {
        Self { schedule, config }
    }

    /// Draw one posterior sample for the real-valued observation
    /// `observation` (shape `(nx, ny)`) under degradation `degradation`
    /// with observation noise level `gamma`, using `predictor` as the
    /// DDPM prior.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid configuration, negative or non-finite
    /// `gamma`, shape mismatch between the observation and the
    /// degradation, a predictor shape refusal, or a tensor backend
    /// failure.
    pub fn sample(
        &self,
        predictor: &dyn EpsilonPredictor,
        degradation: &ConvolutionalDegradation,
        observation: &Tensor<f64>,
        gamma: f64,
    ) -> KwaversResult<Tensor<f64>> {
        self.sample_seeded(predictor, degradation, observation, gamma, self.config.seed)
    }

    /// Draw one posterior sample for a *complex* observation, running
    /// DDRM separately on its real and imaginary parts and returning the
    /// pair — the construction of Zhang et al., Eq. (14), for the
    /// complex beamformed image `s = s^Re + i·s^Im`. The two parts are
    /// drawn with independent noise (seeds derived from
    /// [`DdrmConfig::seed`]).
    ///
    /// `gamma` is the noise level of each real part; for circular
    /// complex noise with `E|n|² = γ_c²` the per-part level is
    /// `γ_c / √2`.
    ///
    /// # Errors
    ///
    /// As [`Self::sample`], for either part.
    pub fn sample_complex_parts(
        &self,
        predictor_re: &dyn EpsilonPredictor,
        predictor_im: &dyn EpsilonPredictor,
        degradation: &ConvolutionalDegradation,
        observation_re: &Tensor<f64>,
        observation_im: &Tensor<f64>,
        gamma: f64,
    ) -> KwaversResult<(Tensor<f64>, Tensor<f64>)> {
        let re = self.sample_seeded(
            predictor_re,
            degradation,
            observation_re,
            gamma,
            self.config.seed,
        )?;
        let im = self.sample_seeded(
            predictor_im,
            degradation,
            observation_im,
            gamma,
            self.config.seed ^ 0x9E37_79B9_7F4A_7C15,
        )?;
        Ok((re, im))
    }

    fn sample_seeded(
        &self,
        predictor: &dyn EpsilonPredictor,
        degradation: &ConvolutionalDegradation,
        observation: &Tensor<f64>,
        gamma: f64,
        seed: u64,
    ) -> KwaversResult<Tensor<f64>> {
        let shape = degradation.shape();
        if observation.shape() != [shape.0, shape.1] {
            return Err(KwaversError::DimensionMismatch(format!(
                "observation shape {:?}, degradation shape {:?}",
                observation.shape(),
                shape
            )));
        }
        let y = tensor_to_vec(observation)?;
        let taus = self.schedule.timestep_subsequence(self.config.num_steps)?;
        let n = shape.0 * shape.1;
        let mut rng = StdRng::seed_from_u64(seed);
        let noise_fields: Vec<Vec<f64>> = (0..=taus.len())
            .map(|_| gaussian_field(&mut rng, n))
            .collect();
        let out = self.sample_with_noise(predictor, degradation, &y, gamma, &noise_fields)?;
        vec_to_tensor(shape, &out)
    }

    /// Deterministic core of [`Self::sample`]: the chain driven by
    /// caller-supplied standard-normal spatial fields (`noise_fields[0]`
    /// for the initialisation, one further field per transition;
    /// `num_steps + 1` fields in total). Exposed to tests so the update
    /// can be checked against hand-computed values with zero noise.
    fn sample_with_noise(
        &self,
        predictor: &dyn EpsilonPredictor,
        degradation: &ConvolutionalDegradation,
        observation: &[f64],
        gamma: f64,
        noise_fields: &[Vec<f64>],
    ) -> KwaversResult<Vec<f64>> {
        self.config.validate()?;
        if !(gamma >= 0.0 && gamma.is_finite()) {
            return Err(KwaversError::Validation(ValidationError::InvalidValue {
                parameter: "gamma".to_owned(),
                value: gamma,
                reason: "observation noise level must be non-negative and finite".to_owned(),
            }));
        }
        let shape = degradation.shape();
        let n = shape.0 * shape.1;
        if observation.len() != n {
            return Err(KwaversError::DimensionMismatch(format!(
                "observation length {}, field length {n}",
                observation.len()
            )));
        }
        let taus = self.schedule.timestep_subsequence(self.config.num_steps)?;
        if noise_fields.len() != taus.len() + 1 || noise_fields.iter().any(|f| f.len() != n) {
            return Err(KwaversError::DimensionMismatch(format!(
                "need {} noise fields of length {n}",
                taus.len() + 1
            )));
        }

        let singular = degradation.singular_values();
        let y_bar = degradation.spectral_observation(observation)?;

        // Initialisation at the largest selected noise level
        // (Kawar et al., Alg. 1): measured bins at N(ȳ, σ² − ν²),
        // unmeasured bins at the prior N(0, σ²).
        let sigma_first = self.schedule.sigma(taus[0]);
        let (mean, std) = spectral_init(&y_bar, singular, gamma, sigma_first);
        let mut x_tilde = draw(&mean, &std, &noise_fields[0], shape);

        // Transitions along the subsequence, then the final transition
        // from t = 0 to σ = 0 (which returns the denoised estimate on
        // every bin the measurement does not pin exactly).
        for (step, window) in taus.windows(2).enumerate() {
            x_tilde = self.transition(
                predictor,
                degradation,
                &y_bar,
                &x_tilde,
                window[0],
                Some(window[1]),
                gamma,
                &noise_fields[step + 1],
            )?;
        }
        let t_last = *taus
            .last()
            .expect("invariant: the subsequence holds at least two timesteps");
        x_tilde = self.transition(
            predictor,
            degradation,
            &y_bar,
            &x_tilde,
            t_last,
            None,
            gamma,
            &noise_fields[taus.len()],
        )?;
        Ok(x_tilde)
    }

    /// One DDRM transition `t → t_next` (`t_next = None` is the terminal
    /// transition to `σ = 0`).
    fn transition(
        &self,
        predictor: &dyn EpsilonPredictor,
        degradation: &ConvolutionalDegradation,
        y_bar: &[Complex64],
        x_tilde: &[f64],
        t: usize,
        t_next: Option<usize>,
        gamma: f64,
        noise_field: &[f64],
    ) -> KwaversResult<Vec<f64>> {
        let shape = degradation.shape();
        let abar_t = self.schedule.alpha_bar(t);
        let (sa, s1a) = (abar_t.sqrt(), (1.0 - abar_t).sqrt());

        // The ε-predictor consumes the variance-preserving state.
        let x_vp: Vec<f64> = x_tilde.iter().map(|v| v * sa).collect();
        let eps_tensor = predictor.predict_noise(&vec_to_tensor(shape, &x_vp)?, t)?;
        if eps_tensor.shape() != [shape.0, shape.1] {
            return Err(KwaversError::DimensionMismatch(format!(
                "predictor returned shape {:?}, expected {:?}",
                eps_tensor.shape(),
                shape
            )));
        }
        let eps = tensor_to_vec(&eps_tensor)?;
        let x0_hat: Vec<f64> = x_vp
            .iter()
            .zip(&eps)
            .map(|(x, e)| (x - s1a * e) / sa)
            .collect();

        let sigma_t = self.schedule.sigma(t);
        let sigma_next = t_next.map_or(0.0, |tn| self.schedule.sigma(tn));
        let (mean, std) = spectral_step(
            &unitary_fft2(x_tilde, shape),
            &unitary_fft2(&x0_hat, shape),
            y_bar,
            degradation.singular_values(),
            gamma,
            sigma_t,
            sigma_next,
            self.config.eta,
            self.config.eta_b,
        );
        Ok(draw(&mean, &std, noise_field, shape))
    }
}

/// The DDRM spectral step: per-bin Gaussian mean and standard deviation
/// for the transition `σ_t → σ_next` (see the module docs for the three
/// cases). `x_tilde`, `x0_hat` and `y_bar` are unitary-basis spectral
/// coefficients; `singular` holds the bins' singular values and `gamma`
/// the observation noise level.
pub(crate) fn spectral_step(
    x_tilde: &[Complex64],
    x0_hat: &[Complex64],
    y_bar: &[Complex64],
    singular: &[f64],
    gamma: f64,
    sigma_t: f64,
    sigma_next: f64,
    eta: f64,
    eta_b: f64,
) -> (Vec<Complex64>, Vec<f64>) {
    let drift = (1.0 - eta * eta).sqrt();
    let mut mean = Vec::with_capacity(x_tilde.len());
    let mut std = Vec::with_capacity(x_tilde.len());
    for (i, &s) in singular.iter().enumerate() {
        if s == 0.0 {
            // Unmeasured bin: the unconditional DDIM-form update.
            mean.push(x0_hat[i] + (x_tilde[i] - x0_hat[i]) * (drift * sigma_next / sigma_t));
            std.push(eta * sigma_next);
            continue;
        }
        let nu = gamma / s;
        if sigma_next < nu {
            // Target level below the bin's observation noise: nudge
            // toward ȳ in proportion to σ_next/ν.
            mean.push(x0_hat[i] + (y_bar[i] - x0_hat[i]) * (drift * sigma_next / nu));
            std.push(eta * sigma_next);
        } else {
            // Observation is the sharper source: blend toward ȳ with
            // weight η_b and remove its noise from the step variance.
            mean.push(x0_hat[i] * (1.0 - eta_b) + y_bar[i] * eta_b);
            std.push((sigma_next * sigma_next - eta_b * eta_b * nu * nu).sqrt());
        }
    }
    (mean, std)
}

/// The DDRM initial distribution at noise level `sigma` (Kawar et al.,
/// Alg. 1): per-bin Gaussian mean and standard deviation.
pub(crate) fn spectral_init(
    y_bar: &[Complex64],
    singular: &[f64],
    gamma: f64,
    sigma: f64,
) -> (Vec<Complex64>, Vec<f64>) {
    let mut mean = Vec::with_capacity(y_bar.len());
    let mut std = Vec::with_capacity(y_bar.len());
    for (i, &s) in singular.iter().enumerate() {
        if s == 0.0 || sigma < gamma / s {
            mean.push(Complex64::new(0.0, 0.0));
            std.push(sigma);
        } else {
            let nu = gamma / s;
            mean.push(y_bar[i]);
            std.push((sigma * sigma - nu * nu).sqrt());
        }
    }
    (mean, std)
}

/// Combine a spectral mean/std with a real white-noise field into the
/// next spatial state: `x = U⁻¹(mean + std ⊙ Û(noise))`. Drawing the
/// noise in the spatial domain keeps the spectrum Hermitian, so the
/// state is exactly real and each bin's complex variance is `std²`.
fn draw(mean: &[Complex64], std: &[f64], noise_field: &[f64], shape: (usize, usize)) -> Vec<f64> {
    let w = unitary_fft2(noise_field, shape);
    let coeffs: Vec<Complex64> = mean
        .iter()
        .zip(std)
        .zip(&w)
        .map(|((m, s), wi)| *m + *wi * *s)
        .collect();
    unitary_ifft2_real(&coeffs, shape)
}

/// Standard-normal field of length `n` from `rng` (Box–Muller; the
/// crate's `rand` dependency carries no distribution module).
fn gaussian_field(rng: &mut StdRng, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
        let u2 = rng.gen::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < n {
            out.push(r * theta.sin());
        }
    }
    out
}

fn tensor_to_vec(t: &Tensor<f64>) -> KwaversResult<Vec<f64>> {
    t.to_vec()
        .map_err(|e| KwaversError::BackendOp(e.to_string()))
}

fn vec_to_tensor(shape: (usize, usize), data: &[f64]) -> KwaversResult<Tensor<f64>> {
    // The explicit-backend constructor pins the backend type parameter
    // (the backend-free `Tensor::from_slice` leaves it ambiguous to
    // inference wherever a closure must be typed, as in `map_err`).
    Tensor::from_slice_on([shape.0, shape.1], data, &coeus_core::MoiraiBackend)
        .map_err(|e| KwaversError::BackendOp(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::diffusion::schedule::LinearSchedule;

    fn c(v: f64) -> Complex64 {
        Complex64::new(v, 0.0)
    }

    #[test]
    fn spectral_step_unmeasured_bin_is_the_unconditional_update() {
        // s = 0: mean = x̂0 + √(1−η²)·σ'·(x̄ − x̂0)/σ, std = η·σ'.
        let (mean, std) = spectral_step(
            &[c(2.0)],
            &[c(1.0)],
            &[c(99.0)],
            &[0.0],
            0.05,
            2.0,
            1.0,
            0.6,
            1.0,
        );
        assert!((mean[0].re - 1.4).abs() < 1e-12, "mean {}", mean[0].re);
        assert!((mean[0].im).abs() < 1e-12);
        assert!((std[0] - 0.6).abs() < 1e-12);
        // The unmeasured update must not depend on the observation.
        let (mean2, _) = spectral_step(
            &[c(2.0)],
            &[c(1.0)],
            &[c(-7.0)],
            &[0.0],
            0.05,
            2.0,
            1.0,
            0.6,
            1.0,
        );
        assert_eq!(mean, mean2);
    }

    #[test]
    fn spectral_step_noisy_bin_nudges_toward_observation() {
        // s = 0.5, γ = 0.3 ⇒ ν = 0.6 > σ' = 0.5:
        // mean = x̂0 + √(1−η²)·σ'·(ȳ − x̂0)/ν = 1 + 0.8·0.5·(1)/0.6.
        let (mean, std) = spectral_step(
            &[c(0.0)],
            &[c(1.0)],
            &[c(2.0)],
            &[0.5],
            0.3,
            2.0,
            0.5,
            0.6,
            1.0,
        );
        let expect = 1.0 + 0.8 * 0.5 / 0.6;
        assert!((mean[0].re - expect).abs() < 1e-12, "mean {}", mean[0].re);
        assert!((std[0] - 0.3).abs() < 1e-12);
    }

    #[test]
    fn spectral_step_sharp_bin_blends_to_observation() {
        // s = 1, γ = 0.1 ⇒ ν = 0.1 < σ' = 0.5, η_b = 1:
        // mean = ȳ, std = √(σ'² − ν²) = √0.24.
        let (mean, std) = spectral_step(
            &[c(0.0)],
            &[c(1.0)],
            &[c(2.0)],
            &[1.0],
            0.1,
            2.0,
            0.5,
            0.6,
            1.0,
        );
        assert!((mean[0].re - 2.0).abs() < 1e-12);
        assert!((std[0] - 0.24_f64.sqrt()).abs() < 1e-12);
        // η_b = 0.5: mean = 1.5, std = √(0.25 − 0.25·0.01).
        let (mean, std) = spectral_step(
            &[c(0.0)],
            &[c(1.0)],
            &[c(2.0)],
            &[1.0],
            0.1,
            2.0,
            0.5,
            0.6,
            0.5,
        );
        assert!((mean[0].re - 1.5).abs() < 1e-12);
        assert!((std[0] - 0.2475_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn spectral_step_noiseless_observation_pins_measured_bins() {
        // γ = 0 ⇒ ν = 0: with η_b = 1 the mean is ȳ at any σ'.
        for sigma_next in [0.0, 0.01, 0.5, 3.0] {
            let (mean, std) = spectral_step(
                &[c(5.0)],
                &[c(1.0)],
                &[c(2.0)],
                &[1.0],
                0.0,
                4.0,
                sigma_next,
                0.85,
                1.0,
            );
            assert!((mean[0].re - 2.0).abs() < 1e-12);
            assert!((std[0] - sigma_next).abs() < 1e-12);
        }
    }

    #[test]
    fn spectral_init_cases() {
        // Measured bin, σ ≥ ν: mean ȳ, std √(σ² − ν²).
        let (mean, std) = spectral_init(&[c(2.0)], &[1.0], 0.1, 2.0);
        assert!((mean[0].re - 2.0).abs() < 1e-12);
        assert!((std[0] - (4.0_f64 - 0.01).sqrt()).abs() < 1e-12);
        // Unmeasured bin: prior N(0, σ²).
        let (mean, std) = spectral_init(&[c(2.0)], &[0.0], 0.1, 2.0);
        assert_eq!(mean[0], c(0.0));
        assert!((std[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn draw_with_zero_noise_returns_the_mean_field() {
        let shape = (4, 4);
        let field: Vec<f64> = (0..16).map(|i| (i as f64) / 7.0 - 1.0).collect();
        let mean = unitary_fft2(&field, shape);
        let std = vec![0.37; 16];
        let out = draw(&mean, &std, &[0.0; 16], shape);
        for (a, b) in out.iter().zip(&field) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn deterministic_core_recovers_field_with_perfect_predictor() {
        use crate::ml::diffusion::degradation::ConvolutionalDegradation;

        struct Perfect {
            schedule: LinearSchedule,
            x0: Vec<f64>,
        }
        impl EpsilonPredictor for Perfect {
            fn predict_noise(
                &self,
                x: &Tensor<f64>,
                timestep: usize,
            ) -> KwaversResult<Tensor<f64>> {
                let abar = self.schedule.alpha_bar(timestep);
                let (sa, s1a) = (abar.sqrt(), (1.0 - abar).sqrt());
                let v = tensor_to_vec(x)?;
                let eps: Vec<f64> = v
                    .iter()
                    .zip(&self.x0)
                    .map(|(xi, x0i)| (xi - sa * x0i) / s1a)
                    .collect();
                Tensor::from_slice_on(x.shape().to_vec(), &eps, &coeus_core::MoiraiBackend)
                    .map_err(|e| KwaversError::BackendOp(e.to_string()))
            }
        }

        let shape = (4, 5);
        let x0: Vec<f64> = (0..20).map(|i| ((i * 7 % 9) as f64) / 4.0 - 1.0).collect();
        let sampler = DdrmSampler::new(LinearSchedule::ddpm(), DdrmConfig::default());
        let h = ConvolutionalDegradation::identity(shape).expect("identity");
        let predictor = Perfect {
            schedule: LinearSchedule::ddpm(),
            x0: x0.clone(),
        };
        let zeros = vec![vec![0.0; 20]; 51];
        let out = sampler
            .sample_with_noise(&predictor, &h, &x0, 0.0, &zeros)
            .expect("sample");
        for (g, e) in out.iter().zip(&x0) {
            assert!((g - e).abs() < 1e-9, "got {g}, expected {e}");
        }
    }

    #[test]
    fn invalid_gamma_and_config_are_refused() {
        let sampler = DdrmSampler::new(LinearSchedule::ddpm(), DdrmConfig::default());
        let h = ConvolutionalDegradation::identity((2, 2)).expect("identity");
        struct Zero;
        impl EpsilonPredictor for Zero {
            fn predict_noise(&self, x: &Tensor<f64>, _t: usize) -> KwaversResult<Tensor<f64>> {
                Tensor::from_slice_on(x.shape().to_vec(), &[0.0; 4], &coeus_core::MoiraiBackend)
                    .map_err(|e| KwaversError::BackendOp(e.to_string()))
            }
        }
        let zeros = vec![vec![0.0; 4]; 51];
        assert!(sampler
            .sample_with_noise(&Zero, &h, &[1.0; 4], -0.1, &zeros)
            .is_err());
        let bad = DdrmSampler::new(
            LinearSchedule::ddpm(),
            DdrmConfig {
                eta: 1.5,
                ..DdrmConfig::default()
            },
        );
        assert!(bad
            .sample_with_noise(&Zero, &h, &[1.0; 4], 0.1, &zeros)
            .is_err());
    }
}
