//! Boundary Element Method (BEM) Solver
//!
//! Implements boundary element methods for acoustic wave problems.
//! BEM only discretizes the boundary of the domain, making it efficient
//! for problems with infinite or large domains.
//!
//! ## Module Structure
//!
//! - [`solver`] — Core `BemSolver` struct, system assembly, and solve logic
//! - [`field`] — Post-processing: vertex normals, incident wave fields, `BemSolution`
//! - `geometry` — Triangle geometry utilities (distance, barycentric coords)
//! - `integrals` — adaptive regular and nearly singular element integrals
//! - [`gmres`] — Preconditioned GMRES iterative solver (Saad & Schultz 1986)
//! - [`green`] — Helmholtz Green's function and derivatives (SSOT)
//! - [`burton_miller`] — the single BEM assembler: CBIE + α·HBIE collocated
//!   on nodal or discontinuous linear elements, or Galerkin on continuous
//!   linear elements (kwavers #1408, #1881)
//! - `kernels` — the four Helmholtz boundary kernels S, K, K', T (SSOT)
//! - `hypersingular` — Guiggiani finite part of the self-element T integral
//! - [`quadrature`] — Gaussian quadrature rules for triangles
//! - `singular` — Duffy transformation for weakly singular integrals
//! - `sauter_schwab` — regularising cube rules for touching Galerkin element
//!   pairs (Sauter & Schwab 2011, §5.2)
//! - `element_pairs` — test × trial element double integrals for the
//!   Galerkin discretisation
//!
//! ## Mathematical Foundation
//!
//! BEM solves the boundary integral equation:
//!
//! c(p) + ∫_Γ G*∂p/∂n dΓ = ∫_Γ p*∂G/∂n dΓ
//!
//! where:
//! - G is the Green's function (fundamental solution)
//! - Γ is the boundary surface
//! - c is the solid angle factor
//!
//! ## Usage
//!
//! ```rust,ignore
//! use kwavers_boundary::BemBoundaryManager;
//! use kwavers_solver::forward::BemSolver;
//!
//! // Create BEM solver
//! let mut solver = BemSolver::new(config, boundary_mesh)?;
//!
//! // Configure boundary conditions
//! let mut boundary_manager = solver.boundary_manager();
//! boundary_manager.add_dirichlet(vec![(node_id, pressure_value)]);
//! boundary_manager.add_radiation(vec![outer_boundary_nodes]);
//!
//! // Solve for surface pressure/velocity
//! let solution = solver.solve(wavenumber, source_terms)?;
//! ```

pub mod burton_miller;
mod element_pairs;
pub mod field;
pub mod geometry;
pub mod gmres;
mod gmres_complex;
pub mod green;
mod hypersingular;
mod integrals;
pub mod kernels;
pub mod planar;
pub mod quadrature;
mod sauter_schwab;
mod sauter_schwab_graded;
mod singular;
pub mod solver;
mod touching_moments;
mod triangle_rules;

pub use burton_miller::{
    AcousticSide, BoundarySystem, BurtonMillerAssembler, BurtonMillerConfig, CollocationLayout,
    Coupling, Discretisation,
};
pub use field::{compute_vertex_normals, plane_wave_incident, BemSolution};
pub use gmres::solve_gmres;
pub use solver::{BemConfig, BemSolver, BoundaryField};
