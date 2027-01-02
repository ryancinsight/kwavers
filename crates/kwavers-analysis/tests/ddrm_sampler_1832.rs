//! Fail-first regression tests for kwavers #1832: the DDRM diffusion
//! restoration sampler (Zhang et al., arXiv:2612.24563, §3.2; Kawar et al.,
//! arXiv:2201.11793).
//!
//! These tests target the public `ml::diffusion` API. On the main branch
//! before the fix they do not compile (the module does not exist); with the
//! sampler implemented they pass.

use coeus_tensor::Tensor;
use kwavers_analysis::ml::diffusion::{
    ConvolutionalDegradation, DdrmConfig, DdrmSampler, EpsilonPredictor, LinearSchedule,
    NoiseSchedule,
};
use kwavers_core::error::{KwaversError, KwaversResult};

fn tensor(shape: (usize, usize), data: &[f64]) -> Tensor<f64> {
    Tensor::from_slice_on([shape.0, shape.1], data, &coeus_core::MoiraiBackend)
        .map_err(|e| KwaversError::BackendOp(e.to_string()))
        .expect("tensor construction")
}

fn to_vec(t: &Tensor<f64>) -> Vec<f64> {
    t.to_vec()
        .map_err(|e| KwaversError::BackendOp(e.to_string()))
        .expect("tensor readback")
}

/// ε-predictor that inverts the forward diffusion exactly for a known
/// clean field `x0`: ε̂(x_t, t) = (x_t − √ᾱ_t·x0) / √(1 − ᾱ_t), so the
/// sampler's denoised estimate x̂_0 equals `x0` at every step.
struct PerfectPredictor {
    schedule: LinearSchedule,
    x0: Vec<f64>,
}

impl EpsilonPredictor for PerfectPredictor {
    fn predict_noise(&self, x: &Tensor<f64>, timestep: usize) -> KwaversResult<Tensor<f64>> {
        let abar = self.schedule.alpha_bar(timestep);
        let (sa, s1a) = (abar.sqrt(), (1.0 - abar).sqrt());
        let v = x
            .to_vec()
            .map_err(|e| KwaversError::BackendOp(e.to_string()))?;
        let eps: Vec<f64> = v
            .iter()
            .zip(&self.x0)
            .map(|(xi, x0i)| (xi - sa * x0i) / s1a)
            .collect();
        Tensor::from_slice_on(x.shape().to_vec(), &eps, &coeus_core::MoiraiBackend)
            .map_err(|e| KwaversError::BackendOp(e.to_string()))
    }
}

/// ε-predictor that always predicts zero noise.
struct ZeroPredictor;

impl EpsilonPredictor for ZeroPredictor {
    fn predict_noise(&self, x: &Tensor<f64>, _timestep: usize) -> KwaversResult<Tensor<f64>> {
        let n: usize = x.shape().iter().product();
        Tensor::from_slice_on(
            x.shape().to_vec(),
            &vec![0.0; n],
            &coeus_core::MoiraiBackend,
        )
        .map_err(|e| KwaversError::BackendOp(e.to_string()))
    }
}

#[test]
fn linear_schedule_endpoints_and_monotonicity() {
    let s = LinearSchedule::ddpm();
    assert_eq!(s.timesteps(), 1000);
    // β_0 = 1e-4 ⇒ ᾱ_0 = 1 − β_0.
    assert!((s.alpha_bar(0) - 0.9999).abs() < 1e-12);
    let mut prev = f64::INFINITY;
    for t in 0..s.timesteps() {
        let a = s.alpha_bar(t);
        assert!(a > 0.0 && a < 1.0, "alpha_bar({t}) = {a}");
        assert!(a < prev, "alpha_bar not strictly decreasing at {t}");
        prev = a;
    }
    // VE noise level σ_t = √((1 − ᾱ_t)/ᾱ_t): near zero at t = 0, large at
    // the noisy end of the schedule.
    assert!(s.sigma(0) < 0.011);
    assert!(s.sigma(999) > 50.0);
    for t in 0..s.timesteps() {
        let expect = ((1.0 - s.alpha_bar(t)) / s.alpha_bar(t)).sqrt();
        assert!((s.sigma(t) - expect).abs() < 1e-12);
    }
}

#[test]
fn subsequence_has_50_steps_with_endpoints() {
    let s = LinearSchedule::ddpm();
    let taus = s.timestep_subsequence(50).expect("subsequence");
    assert_eq!(taus.len(), 50);
    assert_eq!(taus.first(), Some(&999));
    assert_eq!(taus.last(), Some(&0));
    assert!(taus.windows(2).all(|w| w[0] > w[1]), "not decreasing");
    // A one-step subsequence is degenerate and must be refused.
    assert!(s.timestep_subsequence(1).is_err());
    assert!(s.timestep_subsequence(1001).is_err());
}

#[test]
fn ddrm_config_defaults_match_kawar_et_al() {
    let c = DdrmConfig::default();
    // Kawar et al. (2022) defaults, as also used by the reference
    // implementation and DeepInverse: η = 0.85, η_b = 1.0.
    assert!((c.eta - 0.85).abs() < f64::EPSILON);
    assert!((c.eta_b - 1.0).abs() < f64::EPSILON);
    // Zhang et al. use 50 DDRM sampling steps per restoration.
    assert_eq!(c.num_steps, 50);
}

#[test]
fn identity_degradation_has_unit_singular_values() {
    let h = ConvolutionalDegradation::identity((4, 5)).expect("identity");
    assert_eq!(h.shape(), (4, 5));
    assert_eq!(h.singular_values().len(), 20);
    assert!(h.singular_values().iter().all(|&s| (s - 1.0).abs() < 1e-12));
    // H = I must act as the identity on spatial fields.
    let x: Vec<f64> = (0..20).map(|i| i as f64 * 0.25 - 2.0).collect();
    let y = h.apply(&x).expect("apply");
    for (a, b) in y.iter().zip(&x) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn gaussian_blur_singular_values_are_bounded_by_dc_gain() {
    let h = ConvolutionalDegradation::gaussian_blur((16, 16), 0.8, 0.8).expect("blur");
    let sv = h.singular_values();
    assert_eq!(sv.len(), 256);
    assert!(sv.iter().all(|&s| (0.0..=1.0 + 1e-12).contains(&s)));
    let max = sv.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        (max - 1.0).abs() < 1e-9,
        "normalised PSF ⇒ DC gain 1, got {max}"
    );
}

#[test]
fn perfect_predictor_recovers_observation_for_identity_noiseless() {
    // H = I, γ = 0: the posterior collapses onto the observation, so a
    // perfect ε-predictor must return y exactly (paper Cases 1–2 form).
    let shape = (8, 8);
    let x0: Vec<f64> = (0..64)
        .map(|i| ((i * 37 % 13) as f64) / 6.0 - 1.0)
        .collect();
    let sampler = DdrmSampler::new(LinearSchedule::ddpm(), DdrmConfig::default());
    let h = ConvolutionalDegradation::identity(shape).expect("identity");
    let predictor = PerfectPredictor {
        schedule: LinearSchedule::ddpm(),
        x0: x0.clone(),
    };
    let y = tensor(shape, &x0);
    let out = sampler.sample(&predictor, &h, &y, 0.0).expect("sample");
    assert_eq!(out.shape(), &[8, 8]);
    let got = to_vec(&out);
    for (g, e) in got.iter().zip(&x0) {
        assert!((g - e).abs() < 1e-9, "got {g}, expected {e}");
    }
}

#[test]
fn complex_parts_round_trip_for_identity_noiseless() {
    // Paper Eq. 14: DDRM runs separately on Re(s) and Im(s). With H = I,
    // γ = 0 and perfect predictors both parts must round-trip exactly.
    let shape = (6, 6);
    let re: Vec<f64> = (0..36).map(|i| (i as f64) / 35.0 - 0.5).collect();
    let im: Vec<f64> = (0..36).map(|i| 0.25 - (i as f64) / 70.0).collect();
    let sampler = DdrmSampler::new(LinearSchedule::ddpm(), DdrmConfig::default());
    let h = ConvolutionalDegradation::identity(shape).expect("identity");
    let mk = |part: &Vec<f64>| PerfectPredictor {
        schedule: LinearSchedule::ddpm(),
        x0: part.clone(),
    };
    let (out_re, out_im) = sampler
        .sample_complex_parts(
            &mk(&re),
            &mk(&im),
            &h,
            &tensor(shape, &re),
            &tensor(shape, &im),
            0.0,
        )
        .expect("complex sample");
    for (g, e) in to_vec(&out_re).iter().zip(&re) {
        assert!((g - e).abs() < 1e-9);
    }
    for (g, e) in to_vec(&out_im).iter().zip(&im) {
        assert!((g - e).abs() < 1e-9);
    }
}

#[test]
fn gamma_sweep_runs_deterministically_under_blur() {
    // Paper synthetic configuration: blur σ = 0.8 px (Case 3) and the
    // γ ∈ {0.01, 0.03, 0.06} sweep (§5.1/§5.3 of the paper).
    let shape = (16, 16);
    let obs: Vec<f64> = (0..256)
        .map(|i| ((i * 29 % 17) as f64) / 8.0 - 1.0)
        .collect();
    let h = ConvolutionalDegradation::gaussian_blur(shape, 0.8, 0.8).expect("blur");
    let y = tensor(shape, &obs);
    let mut outputs = Vec::new();
    for gamma in [0.01, 0.03, 0.06] {
        let sampler = DdrmSampler::new(LinearSchedule::ddpm(), DdrmConfig::default());
        let out = sampler
            .sample(&ZeroPredictor, &h, &y, gamma)
            .expect("sample");
        assert_eq!(out.shape(), &[16, 16]);
        let v = to_vec(&out);
        assert!(v.iter().all(|x| x.is_finite()), "non-finite output");
        // Same seed ⇒ bit-identical repeat.
        let sampler2 = DdrmSampler::new(LinearSchedule::ddpm(), DdrmConfig::default());
        let out2 = sampler2
            .sample(&ZeroPredictor, &h, &y, gamma)
            .expect("sample repeat");
        assert_eq!(v, to_vec(&out2), "seeded sampling must be reproducible");
        outputs.push(v);
    }
    // The conditioning strength changes with γ, so the three draws must
    // not all coincide.
    assert!(outputs[0] != outputs[1] || outputs[1] != outputs[2]);
}
