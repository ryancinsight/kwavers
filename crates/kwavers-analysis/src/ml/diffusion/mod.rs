//! Diffusion restoration sampling (DDRM) for linear inverse problems.
//!
//! Zhang et al. (arXiv:2612.24563) restore beamformed images by drawing
//! posterior samples from a pretrained DDPM conditioned on the
//! observation through DDRM (Kawar et al., arXiv:2201.11793). This
//! module is that sampler, built from four components:
//!
//! - [`NoiseSchedule`] / [`LinearSchedule`] — the DDPM noise schedule
//!   (linear `β`, `T = 1000` for the paper's pretrained model) with
//!   DDIM-style step control;
//! - [`EpsilonPredictor`] — the noise-prediction network interface; the
//!   pretrained U-Net itself is *not* part of this module (kwavers
//!   #1833), the sampler consumes any implementation over Coeus
//!   tensors;
//! - [`ConvolutionalDegradation`] — the convolutional forward operator
//!   `H`, diagonalised by Apollo-FFT (the paper's spatially invariant
//!   cases: `H = I`, or anisotropic Gaussian blur with
//!   `σ = 0.8 / 1.2` px);
//! - [`DdrmSampler`] — the DDRM posterior sampler: one restoration draw
//!   per call, with the observation level `γ` supplied per problem
//!   (the paper sweeps `γ ∈ {0.01, 0.03, 0.06}`).
//!
//! For complex beamformed data the sampler runs separately on the real
//! and imaginary parts, per Eq. (14) of Zhang et al.
//! ([`DdrmSampler::sample_complex_parts`]). The sample-variance
//! despeckling estimator built on many draws is a separate component
//! (kwavers #1837 family).

pub mod degradation;
pub mod predictor;
pub mod sampler;
pub mod schedule;

pub use degradation::ConvolutionalDegradation;
pub use predictor::EpsilonPredictor;
pub use sampler::{DdrmConfig, DdrmSampler};
pub use schedule::{LinearSchedule, NoiseSchedule};
