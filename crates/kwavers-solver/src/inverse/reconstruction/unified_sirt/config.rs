//! Configuration types for SIRT/ART reconstruction.

use kwavers_math::inverse_problems::RegularizationConfig;
use leto::Array3;
use std::fmt;

/// Algorithm selection for iterative reconstruction.
///
/// The former `Osem` variant was a cyclic ART sweep, not an EM algorithm.
/// Select `Art` for that behavior; no OSEM alias is provided.
///
/// ```compile_fail,E0599
/// use kwavers_solver::inverse::reconstruction::unified_sirt::SirtAlgorithm;
/// let _ = SirtAlgorithm::Osem { num_subsets: 4 };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SirtAlgorithm {
    /// Simultaneous Iterative Reconstruction Technique (stable, slow).
    Sirt,
    /// Algebraic Reconstruction Technique (faster, cyclic).
    Art,
}

impl fmt::Display for SirtAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Sirt => write!(f, "SIRT"),
            Self::Art => write!(f, "ART"),
        }
    }
}

/// Configuration for SIRT-based reconstruction.
#[derive(Debug, Clone)]
pub struct SirtConfig {
    /// Algorithm to use (SIRT or ART).
    pub algorithm: SirtAlgorithm,
    /// Maximum number of iterations.
    pub max_iterations: usize,
    /// Relaxation parameter λ ∈ (0, 1] (typical: 0.5).
    pub relaxation_factor: f64,
    /// Regularization configuration; the default enables Tikhonov 0.01.
    ///
    /// Each iteration is a forward-backward step with step λ
    /// (`relaxation_factor`): the smooth penalties (Tikhonov, L1,
    /// smoothness) are descended at the current iterate together with the
    /// data step, then TV is applied through its proximal operator
    /// `prox_{λ·w_TV·TV}` (exact isotropic TV over all three axes, so
    /// `tv_epsilon` is unused).
    ///
    /// The SIRT preconditioner `C` (reciprocal column sums `1/s_j`) scales
    /// the data gradient only, not the penalty step. The fixed point solves
    /// `C·Aᵀ·R·(A·x − b) + ∇R(x) = 0`: for the separable penalties this
    /// minimises `½‖A·x − b‖²_R + Σ_j s_j·r_j(x_j)`, i.e. each weight is
    /// relative to the preconditioned data term. This keeps the regularized
    /// solution scale-equivariant like unregularized SIRT (A → αA, b → αb
    /// leaves x unchanged; with A = s·I, Tikhonov gives `x = b/(s·(1 + w))`),
    /// so a weight need not be rescaled with the units of A.
    pub regularization: RegularizationConfig,
    /// Convergence tolerance (relative residual on observable rows for SIRT).
    pub tolerance: f64,
    /// Minimum relative residual change to continue iterations.
    /// SIRT reports stagnation above tolerance as nonconvergence.
    pub min_relative_change: f64,
    /// Enable convergence monitoring/logging.
    pub verbose: bool,
}

impl Default for SirtConfig {
    fn default() -> Self {
        Self {
            algorithm: SirtAlgorithm::Sirt,
            max_iterations: 100,
            relaxation_factor: 0.5,
            regularization: RegularizationConfig::default(),
            tolerance: 1e-6,
            min_relative_change: 1e-8,
            verbose: false,
        }
    }
}

impl SirtConfig {
    /// Select SIRT algorithm.
    #[must_use]
    pub fn with_sirt(mut self) -> Self {
        self.algorithm = SirtAlgorithm::Sirt;
        self
    }

    /// Select ART algorithm.
    #[must_use]
    pub fn with_art(mut self) -> Self {
        self.algorithm = SirtAlgorithm::Art;
        self
    }

    /// Set maximum number of iterations.
    #[must_use]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.max_iterations = iterations;
        self
    }

    /// Set relaxation factor (clamped to `[0.001, 1.0]`).
    #[must_use]
    pub fn with_relaxation(mut self, factor: f64) -> Self {
        self.relaxation_factor = factor.clamp(0.001, 1.0);
        self
    }

    /// Set regularization configuration.
    #[must_use]
    pub fn with_regularization(mut self, reg: RegularizationConfig) -> Self {
        self.regularization = reg;
        self
    }

    /// Enable or disable verbose logging.
    #[must_use]
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }
}

/// Result returned from a SIRT/ART reconstruction.
#[derive(Debug, Clone)]
pub struct SirtResult {
    /// Reconstructed image.
    pub image: Array3<f64>,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Final residual norm `‖Ax − b‖`.
    pub final_residual: f64,
    /// Residual norm at each iteration (for convergence analysis).
    pub residual_history: Vec<f64>,
    /// Whether convergence criteria were satisfied. For SIRT, the observable
    /// relative residual must meet tolerance; the full residual is still reported.
    pub converged: bool,
    /// Wall-clock computation time in seconds.
    pub computation_time: f64,
}
