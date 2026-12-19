//! Burton–Miller combined boundary integral equation (CBIE + α·HBIE).
//!
//! [`BurtonMillerAssembler`] is the single assembler of the BEM module. With
//! discontinuous linear elements (the default) every collocation point is a
//! smooth point of the surface, both jump terms are ½ and the hypersingular
//! self-integral is evaluated as a Guiggiani finite part, so the α ≠ 0 system
//! converges under refinement (kwavers #1408, #1881). The earlier nodal
//! collocation of the hypersingular equation diverged (HBIE residual 7.2 →
//! 17.6 → 38.5 over three icosphere levels) and is now refused.
//!
//! [`Discretisation::GalerkinLinear`] is the second approach: continuous
//! piecewise-linear elements tested by the same hat functions, with the
//! hypersingular operator in Maue's weakly singular form and Sauter–Schwab
//! rules for touching element pairs (`galerkin.rs`).

mod assembler;
mod config;
#[cfg(test)]
mod convergence_tests;
mod galerkin;
mod layout;
#[cfg(test)]
pub(crate) mod test_mesh;
#[cfg(test)]
mod tests;

pub use assembler::{BoundarySystem, BurtonMillerAssembler};
pub use config::{AcousticSide, BurtonMillerConfig, Coupling, Discretisation};
pub use layout::{CollocationLayout, DISCONTINUOUS_OFFSET};
