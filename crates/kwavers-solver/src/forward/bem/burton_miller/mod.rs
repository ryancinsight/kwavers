//! Burton–Miller combined boundary integral equation (CBIE + α·HBIE).
//!
//! Only α = 0 (plain CBIE) is verified. With α ≠ 0 the hypersingular part is
//! not regularised on continuous linear elements and diverges under mesh
//! refinement: the HBIE residual of an exact plane-wave solution on an
//! icosphere grew 7.2 → 17.6 → 38.5 over three refinement levels (kwavers
//! #1408). See [`BurtonMillerAssembler`].

mod assembler;
mod config;
mod layout;
#[cfg(test)]
pub(crate) mod test_mesh;
#[cfg(test)]
mod tests;

pub use assembler::{BoundarySystem, BurtonMillerAssembler};
pub use config::{AcousticSide, BurtonMillerConfig, Coupling, Discretisation};
pub use layout::{CollocationLayout, DISCONTINUOUS_OFFSET};
