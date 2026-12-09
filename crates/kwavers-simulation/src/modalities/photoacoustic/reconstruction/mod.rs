//! Image Reconstruction Algorithms for Photoacoustic Imaging
//!
//! Implements reconstruction algorithms for photoacoustic image formation
//! from time-resolved pressure measurements at detector arrays.
//!
//! ## Mathematical Foundation
//!
//! ### Universal Back-Projection (UBP)
//!
//! The initial pressure is recovered by back-projecting each detector's
//! signal at the forward arrival time `τ = |r − r_d|/c`, with the
//! derivative term and solid-angle weighting of Xu & Wang (2005):
//!
//! ```text
//! p₀(r) = (1/Ω(r)) · Σ_d ΔΩ_d(r) · [ 2·p_d(τ) − 2τ · ∂p_d/∂t (τ) ]
//! ```
//!
//! where `ΔΩ_d(r) = cos θ_d · ΔS_d / |r − r_d|²` is the solid angle
//! subtended by detector `d`'s surface patch at `r` and `Ω(r)` is the
//! total subtended solid angle. See [`core`] for the conventions used.
//! This is a back-projection, not wave-equation time reversal: no field
//! is re-propagated.
//!
//! ## References
//!
//! - Xu & Wang (2005): "Universal back-projection algorithm for photoacoustic computed tomography"
//!   *Physical Review E* 71(1), 016706.
//! - Treeby et al. (2010): "k-Wave: MATLAB toolbox for simulation and reconstruction"
//!   *Journal of Biomedical Optics* 15(2), 021314.

pub mod core;
#[cfg(test)]
mod tests;

pub use core::{
    compute_detector_positions, interpolate_detector_signal, universal_back_projection,
};
