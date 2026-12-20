//! Inverse Problem Solvers and Utilities
//!
//! This module provides mathematical foundations for solving inverse problems,
//! including regularization methods, iterative solvers, and algorithmic tools.
//!
//! **Structure**:
//! - `regularization`: Tikhonov, TV, L1, smoothness regularization (SSOT)
//! - `iterative`: CG, LSQR, BiCGSTAB solvers (via linear_algebra SSOT)
//!
//! **Design Principle**: Single Source of Truth (SSOT) for all inverse problem utilities.
//! All higher-level inverse solvers (SIRT, FWI, etc.) use these foundational components.

pub mod constrained;
pub mod parameter_selection;
pub mod pnp;
pub mod regularization;

pub use constrained::{projected_gradient_descent, BoxConstraints};
pub use parameter_selection::{l_curve_corner, morozov_lambda};
pub use pnp::tv_denoise_chambolle;
pub use regularization::{
    add_smoothness_gradient, add_tv_gradient, smoothness_energy, soft_threshold, tv_energy,
    CompactGridGraph, GridGraph, ModelRegularizer, ModelRegularizer1D, ModelRegularizer2D,
    ModelRegularizer3D, RegularizationConfig, RegularizationWeight, TvCertificate, TvProximal,
    TvProximalSolution,
};
