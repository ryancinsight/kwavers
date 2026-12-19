use super::FemHelmholtzSolver;
use kwavers_core::error::KwaversResult;

impl FemHelmholtzSolver {
    /// Solve the assembled sparse Helmholtz system via right-preconditioned BiCGSTAB.
    ///
    /// Uses `self.config.tolerance`, `self.config.max_iterations`, and
    /// `self.config.preconditioner` (`None`, `Diagonal` Jacobi, or `ILU` zero-fill)
    /// without materializing a dense matrix.
    ///
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] for invalid solver tolerances,
    ///   zero iteration budgets, or malformed/mismatched CSR dimensions.
    /// - Returns [`crate::KwaversError::FeatureNotAvailable`] when `AMG` is selected.
    /// - Returns [`crate::KwaversError::Numerical`] on singular pivots, BiCGSTAB
    ///   breakdown, or failure to converge within `max_iterations`.
    pub fn solve_system(&mut self) -> KwaversResult<()> {
        self.solve_system_sparse()
    }
}
