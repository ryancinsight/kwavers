//! Main coupling interface between PSTD and FDTD domains

pub mod core;
mod face;
pub mod types;

pub use core::CouplingInterface;
pub use types::InterfaceCoupling;
