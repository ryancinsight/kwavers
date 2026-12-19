//! FEM Helmholtz solver configuration types.

/// Preconditioner selection for the sparse right-preconditioned BiCGSTAB solve.
///
/// # Status
/// - `None` — no preconditioning.
/// - `Diagonal` — Jacobi diagonal preconditioning (`M = diag(A)`).
/// - `ILU` — zero-fill incomplete LU factorization (`ILU(0)`) on the CSR pattern.
/// - `AMG` — returns `FeatureNotAvailable`; complex indefinite Helmholtz operators
///   require a shifted-Laplacian multigrid formulation rather than plain SPD AMG.
#[derive(Debug, Clone, Copy)]
pub enum FemPreconditionerType {
    /// No preconditioning.
    None,
    /// Diagonal (Jacobi) preconditioning.
    Diagonal,
    /// Zero-fill incomplete LU factorization (`ILU(0)`).
    ILU,
    /// Algebraic multigrid (unsupported for complex indefinite Helmholtz).
    AMG,
}

/// Configuration for the P1 tetrahedral FEM Helmholtz solver.
#[derive(Debug, Clone)]
pub struct FemHelmholtzConfig {
    /// Polynomial degree for basis functions (currently P1 is always used).
    pub polynomial_degree: usize,
    /// Wavenumber k for the Helmholtz equation ∇²u + k²u = −f.
    pub wavenumber: f64,
    /// BiCGSTAB convergence tolerance.
    pub tolerance: f64,
    /// Maximum BiCGSTAB iterations.
    pub max_iterations: usize,
    /// HelmholtzPreconditioner applied to the linear system.
    pub preconditioner: FemPreconditionerType,
    /// Enable radiation (absorbing) boundary conditions.
    pub radiation_boundary: bool,
}

impl Default for FemHelmholtzConfig {
    fn default() -> Self {
        Self {
            polynomial_degree: 1,
            wavenumber: 1.0,
            tolerance: 1e-8,
            max_iterations: 1000,
            preconditioner: FemPreconditionerType::Diagonal,
            radiation_boundary: true,
        }
    }
}
