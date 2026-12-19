//! Robust linear algebra solvers for photoacoustic reconstruction.
//!
//! Provides numerically stable solvers for the inverse problems in photoacoustic
//! imaging, partitioned by regularization family:
//!
//! - `tikhonov` — Tikhonov regularized least squares (CGNE).
//! - `tv_l1` — Total Variation (ISTA) and L1/Lasso (FISTA) regularization.
//! - `svd` — Bounded truncated SVD on Leto's Golub–Reinsch SVD.
//! - `sparse_lsqr` — Large unregularized least-squares on Athena.

mod svd;
mod sparse_lsqr;
mod tikhonov;
mod tv_l1;

pub(crate) use tv_l1::tv_proximal;

use athena_core::Termination;

/// Convergence information for a model-based TV reconstruction.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotoacousticTvReport {
    /// Initial stationarity, convergence, budget exhaustion, or stalled descent.
    pub termination: Termination,
    /// Number of accepted outer ISTA updates.
    pub iterations: usize,
    /// Upper bound on the Euclidean norm of the proximal-gradient mapping
    /// at the returned image, including the error from the bounded proximal
    /// solve. Convergence uses this bound with the solver's absolute tolerance.
    pub gradient_mapping_norm_bound: f64,
}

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
