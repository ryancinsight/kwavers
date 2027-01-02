//! Robust Principal Component Analysis (RPCA) clutter filtering for
//! ultrafast power Doppler and functional ultrasound.
//!
//! # Mathematical foundation
//!
//! A beamformed slow-time ensemble is reshaped into a Casorati matrix
//! `X ∈ ℂ^(P×T)` (one row per spatial pixel, one column per frame) and
//! modelled as
//!
//! ```text
//! X = C + B + N,
//! ```
//!
//! where `C` is the low-rank tissue (clutter) component, `B` the sparse
//! blood component, and `N` unstructured noise. Following Candès et al.
//! (2011), the non-convex rank/sparsity problem is replaced by the convex
//! Principal Component Pursuit
//!
//! ```text
//! min_{C + B = X}  ‖C‖_* + λ ‖B‖_1,
//! ```
//!
//! with `‖·‖_*` the nuclear norm and `‖·‖_1` the entrywise ℓ₁ norm. The
//! solver is the Alternating Direction Method of Multipliers (ADMM) on
//! the augmented Lagrangian
//!
//! ```text
//! L(C, B, Y) = ‖C‖_* + λ‖B‖_1 + ⟨Y, X − C − B⟩ + (μ/2)‖X − C − B‖²_F,
//! ```
//!
//! alternating a singular value thresholding (SVT) step for `C`, a
//! complex soft-thresholding step for `B`, and the multiplier update for
//! `Y`, until the relative primal residual `‖X − C − B‖_F / ‖X‖_F` falls
//! below the configured tolerance.
//!
//! The SVT step is evaluated through the Gram matrix on the smaller side
//! of `X` (`X^H X` or `X X^H`), whose Hermitian eigendecomposition is
//! supplied by `leto_ops::hermitian_eigen_jacobi`. Forming the Gram
//! matrix squares the condition number, so singular values below roughly
//! `sqrt(ε) · σ₁` are not resolved; the SVT operator only thresholds
//! singular values against `1/μ`, and components under that floor are
//! annihilated by the threshold in any case.
//!
//! # Parameters not stated by Xue et al. (2026)
//!
//! Xue et al. state the objective, the augmented Lagrangian, and the
//! termination rule (relative residual below a threshold, or a maximum
//! iteration count) but give no numerical values for `λ`, `μ`, the
//! threshold, or the iteration cap. The defaults here are the standard
//! literature choices, recorded so the substitution is explicit:
//!
//! - `λ = 1 / sqrt(max(P, T))` — Candès et al. (2011), the reference
//!   Xue et al. cite for the convex formulation.
//! - `μ = (P · T) / (4 ‖X‖₁)` — the penalty heuristic of Lin et al.
//!   (2013) for this problem class, with `‖X‖₁` the entrywise ℓ₁ norm.
//! - tolerance `1e-7`, maximum `2000` iterations.
//!
//! # References
//!
//! - Xue, Q., et al. (2026). "Enhanced ultrafast ultrasound
//!   microvascular imaging via robust principal component analysis
//!   filtering integrated with angle-domain nonlinear compounding."
//!   *Quantitative Imaging in Medicine and Surgery*, 16(12).
//!   DOI: 10.21037/qims-2026-0920
//! - Candès, E. J., Li, X., Ma, Y., & Wright, J. (2011). "Robust
//!   principal component analysis?" *Journal of the ACM*, 58(3).
//!   DOI: 10.1145/1970392.1970395
//! - Lin, Z., Chen, M., & Ma, Y. (2013). "The Augmented Lagrange
//!   Multiplier Method for Exact Recovery of Corrupted Low-Rank
//!   Matrices." *Journal of Structural Geology* / arXiv:1009.5055.

use kwavers_core::error::{KwaversError, KwaversResult};

pub mod grouped;

mod filter;
mod svt;

#[cfg(test)]
mod tests;

/// Configuration for the ADMM RPCA solver.
#[derive(Debug, Clone)]
pub struct RpcaConfig {
    /// Sparsity weight `λ` of the convex objective. `None` selects the
    /// Candès et al. default `1 / sqrt(max(P, T))` for the matrix being
    /// decomposed.
    pub lambda: Option<f64>,
    /// ADMM penalty parameter `μ`. `None` selects the Lin et al.
    /// heuristic `(P · T) / (4 ‖X‖₁)` for the matrix being decomposed.
    pub mu: Option<f64>,
    /// Termination threshold on the relative primal residual
    /// `‖X − C − B‖_F / ‖X‖_F`.
    pub tolerance: f64,
    /// Maximum ADMM iterations before returning the best iterate with
    /// `converged == false`.
    pub max_iterations: usize,
}

impl Default for RpcaConfig {
    fn default() -> Self {
        Self {
            lambda: None,
            mu: None,
            tolerance: 1e-7,
            max_iterations: 2000,
        }
    }
}

impl RpcaConfig {
    /// Validate the configuration.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` for a non-positive or
    ///   non-finite tolerance, a zero iteration cap, or a non-positive
    ///   explicit `λ` / `μ`.
    pub fn validate(&self) -> KwaversResult<()> {
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "RPCA tolerance must be positive and finite".to_owned(),
            ));
        }
        if self.max_iterations == 0 {
            return Err(KwaversError::InvalidInput(
                "RPCA max_iterations must be at least 1".to_owned(),
            ));
        }
        if let Some(lambda) = self.lambda {
            if !lambda.is_finite() || lambda <= 0.0 {
                return Err(KwaversError::InvalidInput(
                    "RPCA lambda must be positive and finite".to_owned(),
                ));
            }
        }
        if let Some(mu) = self.mu {
            if !mu.is_finite() || mu <= 0.0 {
                return Err(KwaversError::InvalidInput(
                    "RPCA mu must be positive and finite".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

pub use filter::{RpcaDecomposition, RpcaFilter};
