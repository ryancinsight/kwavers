//! Differential operators module for discretized grids
//!
//! This module provides modular differential operators:
//! - Information Expert: Each operator type owns its implementation
//! - Single Responsibility: Separate modules for each operator category
//! - High Cohesion: Related operations grouped together

pub mod coefficients;
pub mod curl;
pub mod dense_table;
pub mod dispersion_symbol;
pub mod divergence;
pub mod drp;
pub mod gradient;
pub mod gradient_optimized;
pub mod laplacian;
mod neighbors;
mod stencil;

// Re-export main types
pub use coefficients::{FDCoefficients, FdAccuracyOrder};
pub use curl::{curl, curl_into};
pub use dense_table::DenseTable;
pub use dispersion_symbol::StencilSet;
pub use divergence::{divergence, divergence_into};
pub use drp::{DrpCoefficientSet, DrpCoefficients, DrpStencilClass};
pub use gradient::gradient;
pub use gradient_optimized::{GradientCache, GradientOperator, GradientOperatorBuilder};
pub use laplacian::laplacian;
