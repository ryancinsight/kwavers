//! FEM Boundary Conditions for Variational Methods
//!
//! Handles boundary conditions for finite element and other variational methods.

pub mod boundary_mass;
pub mod manager;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_order;
#[cfg(test)]
mod tests_surface;
pub mod types;

pub use manager::FemBoundaryManager;
pub use types::{BoundaryMassScheme, FemBoundaryCondition, FemBoundaryFace};
