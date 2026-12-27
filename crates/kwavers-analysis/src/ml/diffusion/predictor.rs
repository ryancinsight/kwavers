//! The noise-prediction network interface for the DDRM sampler.
//!
//! DDRM conditions a *pretrained, unconditional* DDPM on the observation;
//! the sampler never owns the network. It only needs the ε-prediction
//! contract of Ho et al.: given the noisy state `x_t` (variance-preserving
//! scaling) and the timestep `t`, predict the noise `ε` that was added,
//!
//! ```text
//! x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε.
//! ```
//!
//! The denoised estimate the sampler consumes is recovered as
//! `x̂_0 = (x_t − √(1 − ᾱ_t) · ε̂_θ(x_t, t)) / √ᾱ_t`.
//!
//! Tensors are Coeus tensors (the atlas ML stack): a Coeus U-Net — the
//! pretrained ImageNet DDPM of Zhang et al. (arXiv:2612.24563, §5.1) once
//! its weights are loadable (kwavers #1833) — implements this trait
//! directly, as do analytic test doubles.

use coeus_tensor::Tensor;
use kwavers_core::error::KwaversResult;

/// An ε-prediction (noise-prediction) network over Coeus tensors.
///
/// Implementations must return a tensor of the same shape as the input
/// state. `timestep` is the schedule index `t ∈ [0, T)` of the noisy
/// state, in the variance-preserving parameterisation.
pub trait EpsilonPredictor {
    /// Predict the noise component of `x` at `timestep`.
    ///
    /// # Errors
    ///
    /// Returns an error when the network cannot evaluate the state
    /// (backend failure, shape refusal, …).
    fn predict_noise(&self, x: &Tensor<f64>, timestep: usize) -> KwaversResult<Tensor<f64>>;
}
