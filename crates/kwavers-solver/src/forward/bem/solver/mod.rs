//! BEM Solver — Boundary Element Method for Acoustic Scattering
//!
//! ## Boundary Integral Equation (Helmholtz)
//!
//! For the exterior acoustic problem at wavenumber k = ω/c, the Kirchhoff-Helmholtz
//! integral representation of the scattered pressure p at any point r outside Γ is:
//! ```text
//!   c(r) p(r) + ∫_Γ ∂G(r,r')/∂n(r') p(r') dΓ = ∫_Γ G(r,r') ∂p/∂n(r') dΓ
//! ```
//! where G(r,r') = exp(ik|r−r'|) / (4π|r−r'|) is the 3D free-space Helmholtz
//! Green's function, c(r) = 0.5 on smooth boundary, 1 in the exterior.
//!
//! ## Burton-Miller CFIE (spurious resonance suppression)
//!
//! The exterior BIE alone fails at the interior Dirichlet eigenfrequencies of
//! the scatterer. [`BemSolver::solve_rigid`] solves the Burton–Miller
//! combination CBIE + α·HBIE on discontinuous linear elements, assembled by
//! [`crate::forward::bem::BurtonMillerAssembler`] (the same assembler that
//! builds the CBIE of [`BemSolver::assemble_system`]); α defaults to
//! [`Coupling::Optimal`] (see its docs for the sign convention).
//! [`BemConfig::discretisation`] selects the Galerkin formulation on
//! continuous linear elements instead ([`Discretisation::GalerkinLinear`]).
//!
//! ## References
//!
//! - Burton AJ, Miller GF (1971). Proc. R. Soc. Lond. A 323:201–210.
//! - Amini S (1990). On the choice of the coupling parameter in boundary
//!   integral formulations of the exterior acoustic problem. Appl. Anal.
//!   35:75–92.
//! - Colton D, Kress R (1998). *Inverse Acoustic and Electromagnetic Scattering Theory*. Springer.
//! - Wu TW (2000). *Boundary Element Acoustics*. WIT Press.

mod assembly;
mod construction;
mod rigid;
pub use rigid::BoundaryField;
#[cfg(test)]
mod robin_tests;
mod solution;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod validation_tests;

use crate::forward::bem::burton_miller::{
    AcousticSide, BoundarySystem, Coupling, Discretisation,
};
use crate::forward::bem::gmres::ComplexSolveWorkspace;
use assembly::{Assembled, CbieMatrices};
use kwavers_boundary::BemBoundaryManager;
use std::collections::HashMap;

/// Configuration for BEM solver
#[derive(Debug, Clone)]
pub struct BemConfig {
    /// Wavenumber for Helmholtz equation
    pub wavenumber: f64,
    /// Speed of sound (m/s), used to derive wavenumber from frequency
    pub sound_speed: f64,
    /// Excitation frequency (Hz)
    pub frequency: f64,
    /// Burton–Miller coupling rule of [`BemSolver::solve_rigid`]
    pub coupling: Coupling,
    /// Discretisation of [`BemSolver::solve_rigid`]:
    /// [`Discretisation::GalerkinLinear`] (default; second-order L² error,
    /// about 10× more accurate per unknown on the rigid sphere at ka = π) or
    /// [`Discretisation::DiscontinuousLinear`] collocation (cheaper assembly
    /// per unknown, first-order HBIE)
    pub discretisation: Discretisation,
    /// Side of the closed boundary mesh holding the acoustic medium for
    /// [`BemSolver::solve`] and [`BemSolver::assemble_system`]. Defaults to
    /// [`AcousticSide::Interior`] for standalone interior CBIE solves; coupled
    /// exterior solvers (such as `BemFemCoupler`) select
    /// [`AcousticSide::Exterior`] (#2181).
    pub side: AcousticSide,
    /// Relative residual tolerance of the GMRES solve
    pub tolerance: f64,
    /// Maximum GMRES (Krylov) iterations
    pub max_iterations: usize,
    /// Solve by dense Gaussian elimination instead of GMRES
    pub use_direct_solver: bool,
}

impl Default for BemConfig {
    fn default() -> Self {
        use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        Self {
            wavenumber: 1.0,
            sound_speed: SOUND_SPEED_TISSUE,
            frequency: MHZ_TO_HZ,
            coupling: Coupling::Optimal,
            discretisation: Discretisation::GalerkinLinear,
            side: AcousticSide::Interior,
            tolerance: 1e-8,
            max_iterations: 1000,
            use_direct_solver: false,
        }
    }
}

/// BEM solver for acoustic boundary element problems
#[derive(Debug)]
pub struct BemSolver {
    /// Solver configuration (public so coupled solvers can update wavenumber/frequency)
    pub config: BemConfig,
    /// Boundary mesh vertices
    pub vertices: Vec<[f64; 3]>,
    /// Boundary triangles (vertex index triples, CCW outward winding)
    pub triangles: Vec<[usize; 3]>,
    /// Map from global mesh node index to local BEM node index
    pub(self) global_to_local_node: HashMap<usize, usize>,
    /// Boundary condition manager
    pub(self) boundary_manager: BemBoundaryManager,
    /// CBIE matrices H and G of [`BemSolver::solve`] (lazy-assembled, keyed
    /// by the assembler configuration, so by the wavenumber, and the mesh
    /// they were built for)
    pub(self) cbie: Option<Assembled<CbieMatrices>>,
    /// Burton–Miller system of the rigid-scattering solve (lazy-assembled,
    /// keyed the same way)
    pub(self) rigid_system: Option<Assembled<BoundarySystem>>,
    /// Reusable Krylov and matvec buffers, independent of the matrix cache key.
    pub(self) complex_workspace: ComplexSolveWorkspace,
}
