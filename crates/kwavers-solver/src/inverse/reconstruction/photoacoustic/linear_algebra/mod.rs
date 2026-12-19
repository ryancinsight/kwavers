//! Robust linear algebra solvers for photoacoustic reconstruction.
//!
//! Provides numerically stable solvers for the inverse problems in photoacoustic
//! imaging, partitioned by regularization family:
//!
//! - `tikhonov` — Tikhonov regularized least squares (CGNE).
//! - `tv_l1` — Total Variation (ISTA) and L1/Lasso (FISTA) regularization.
//! - `svd` — Bounded truncated SVD on Leto's Golub–Reinsch SVD.
//! - `sparse_lsqr` — Large unregularized least-squares on Athena.

mod sparse_lsqr;
mod svd;
mod tikhonov;
mod tv_l1;

pub(crate) use tv_l1::tv_proximal;

/// Linear algebra solver with various regularization methods.
#[derive(Debug)]
pub struct PhotoacousticLinearSolver {
    pub(super) max_iterations: usize,
    pub(super) tolerance: f64,
}

impl PhotoacousticLinearSolver {
    /// Create a new linear solver with default parameters
    /// (`max_iterations = 1000`, `tolerance = 1e-8`).
    pub fn new() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: 1e-8,
        }
    }
}
