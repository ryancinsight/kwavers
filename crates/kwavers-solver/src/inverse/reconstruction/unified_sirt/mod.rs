//! Unified SIRT/ART reconstruction interface.

pub mod config;
pub mod reconstructor;
mod regularized;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_penalties;

pub use config::{SirtAlgorithm, SirtConfig, SirtResult};
pub use reconstructor::SirtReconstructor;
