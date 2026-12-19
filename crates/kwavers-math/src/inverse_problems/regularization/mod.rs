//! Regularization Methods for Ill-Posed Inverse Problems
//!
//! Provides Tikhonov (L2), Total Variation, Smoothness (Laplacian), L1 (Lasso),
//! and depth-weighting regularization for 1D, 2D, and 3D model arrays.
//!
//! **References**:
//! - Tikhonov & Arsenin (1977): "Solutions of Ill-posed Problems"
//! - Rudin, Osher, Fatemi (1992): "Nonlinear total variation based noise removal"
//! - Hastie, Tibshirani, Wainwright (2015): "Statistical Learning with Sparsity"

pub mod config;
mod ops;
mod proximal;
pub mod regularizer_1d;
pub mod regularizer_2d;
pub mod regularizer_3d;
mod smoothness;
mod total_variation;
mod tv_proximal;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_proximal;
#[cfg(test)]
mod tests_tv;
#[cfg(test)]
mod tests_tv_proximal;

pub use config::RegularizationConfig;
pub use proximal::soft_threshold;
pub use regularizer_1d::ModelRegularizer1D;
pub use regularizer_2d::ModelRegularizer2D;
pub use regularizer_3d::ModelRegularizer3D;
pub use smoothness::{add_masked_smoothness_gradient, add_smoothness_gradient, smoothness_energy};
pub use total_variation::{add_tv_gradient, tv_energy};
pub use tv_proximal::{TvCertificate, TvProximal, TvProximalSolution};
