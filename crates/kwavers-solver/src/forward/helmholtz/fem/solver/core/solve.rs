use super::super::config::FemPreconditionerType;
use super::bicgstab::solve_bicgstab;
use super::operator::CsrOperator;
use super::FemHelmholtzSolver;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::Complex64;
use leto::Array1;

impl FemHelmholtzSolver {
    /// Solve the assembled system `A·u = rhs` with complex BiCGSTAB.
    ///
    /// The system is applied through its CSR operator — it is never
    /// densified. `config.tolerance` and `config.max_iterations` are
    /// honoured: convergence requires `‖r‖₂ ≤ tolerance · ‖rhs‖₂`, and
    /// non-convergence is an error, not a silent approximate answer.
    ///
    /// Preconditioners:
    /// - `None` — unpreconditioned BiCGSTAB.
    /// - `Diagonal` — Jacobi preconditioning with `1/Aᵢᵢ` (entries whose
    ///   diagonal is missing or exactly zero fall back to `1`).
    /// - `ILU` / `AMG` — return `FeatureNotAvailable` until real
    ///   factorisation/multigrid backends exist.
    ///
    /// On success the iteration count and final relative residual are
    /// recorded and readable via `solve_iterations()` /
    /// `solve_relative_residual()`.
    /// # Errors
    /// - Returns [`crate::KwaversError::FeatureNotAvailable`] if the precondition for a FeatureNotAvailable-class constraint is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn solve_system(&mut self) -> KwaversResult<()> {
        let jacobi = match self.config.preconditioner {
            FemPreconditionerType::None => None,
            FemPreconditionerType::Diagonal => {
                let n = self.system_matrix.rows;
                let mut inv_diag = vec![Complex64::new(1.0, 0.0); n];
                for (row, entry) in inv_diag.iter_mut().enumerate() {
                    if let Some(diag) = self.system_matrix.get_diagonal(row) {
                        if diag.norm_sqr() > 0.0 {
                            *entry = Complex64::new(1.0, 0.0) / diag;
                        }
                    }
                }
                Some(inv_diag)
            }
            FemPreconditionerType::ILU => {
                return Err(KwaversError::FeatureNotAvailable(
                    "FEM Helmholtz ILU preconditioner requires a real sparse incomplete factorization backend".to_owned(),
                ))
            }
            FemPreconditionerType::AMG => {
                return Err(KwaversError::FeatureNotAvailable(
                    "FEM Helmholtz AMG preconditioner requires a real multigrid hierarchy backend".to_owned(),
                ))
            }
        };

        let operator = CsrOperator::new(&self.system_matrix);
        let rhs_vec = self
            .rhs
            .as_slice()
            .expect("invariant: FEM right-hand side array is contiguous")
            .to_vec();
        let (solution, report) = solve_bicgstab(
            &operator,
            &rhs_vec,
            jacobi.as_deref(),
            self.config.tolerance,
            self.config.max_iterations,
        )?;

        let mut solution_array = Array1::<Complex64>::zeros([solution.len()]);
        solution_array
            .as_slice_mut()
            .expect("invariant: FEM solution array is contiguous")
            .copy_from_slice(&solution);
        self.solution = solution_array;
        self.solve_iterations = report.iterations;
        self.solve_relative_residual = report.relative_residual;
        Ok(())
    }
}
