//! Regularization Methods for Ill-Posed Inverse Problems
//!
//! Provides Tikhonov (L2), Total Variation, Smoothness (Laplacian), L1 (Lasso),
//! and depth-weighting regularization for 1D, 2D, and 3D model arrays.
//!
//! **References**:
//! - Tikhonov & Arsenin (1977): "Solutions of Ill-posed Problems"
//! - Rudin, Osher, Fatemi (1992): "Nonlinear total variation based noise removal"
//! - Hastie, Tibshirani, Wainwright (2015): "Statistical Learning with Sparsity"

mod compact_graph;
pub mod config;
mod grid_graph;
mod ops;
mod proximal;
pub mod regularizer;
mod smoothness;
mod total_variation;
mod tv_proximal;
mod weight;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_graph_build;
#[cfg(test)]
mod tests_grid_graph;
#[cfg(test)]
mod tests_proximal;
#[cfg(test)]
mod tests_tv;
#[cfg(test)]
mod tests_tv_proximal;
#[cfg(test)]
mod tests_weight;

pub use compact_graph::CompactGridGraph;
pub use config::RegularizationConfig;
pub use grid_graph::GridGraph;
pub use proximal::soft_threshold;
pub use regularizer::{
    ModelRegularizer, ModelRegularizer1D, ModelRegularizer2D, ModelRegularizer3D,
};
pub use smoothness::{add_smoothness_gradient, smoothness_energy};
pub use total_variation::{add_tv_gradient, tv_energy};
pub use tv_proximal::{TvCertificate, TvProximal, TvProximalSolution};
pub use weight::RegularizationWeight;
