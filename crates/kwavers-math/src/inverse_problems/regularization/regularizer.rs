//! `ModelRegularizer<N>` — the Tikhonov, TV, smoothness and L1 penalty
//! gradients on an `N`-dimensional model, one implementation for every rank
//! (`ModelRegularizer1D/2D/3D` are its aliases).

use super::{
    config::RegularizationConfig, grid_graph::GridGraph, ops::for_each_pair_mut, smoothness,
    total_variation,
};
use leto::{Array, VecStorage};

/// Adds the gradients of the configured penalties to a model gradient.
///
/// The TV and smoothness terms are taken on a [`GridGraph`] passed to
/// [`Self::apply_to_gradient`], which carries the grid spacing (physical
/// units for [`GridGraph::new`], voxel units for [`GridGraph::unit`]) and
/// any frozen voxels.
#[derive(Debug)]
pub struct ModelRegularizer<const N: usize> {
    config: RegularizationConfig,
}

/// Regularizer for 1-D vector models.
pub type ModelRegularizer1D = ModelRegularizer<1>;
/// Regularizer for 2-D models (e.g. 2-D velocity inversions).
pub type ModelRegularizer2D = ModelRegularizer<2>;
/// Regularizer for 3-D models.
pub type ModelRegularizer3D = ModelRegularizer<3>;

impl<const N: usize> ModelRegularizer<N> {
    /// Create a regularizer from its configuration.
    #[must_use]
    pub const fn new(config: RegularizationConfig) -> Self {
        Self { config }
    }

    /// Add every active penalty's gradient at `model` to `gradient`: Tikhonov
    /// `t·m`, smoothed TV `λ·Dᵀ(Dm/√(|Dm|² + ε))`, smoothness `w·L·m` and L1
    /// `l·sign(m)`, with `D` and `L` those of `graph` (see the shared
    /// `total_variation` and `smoothness` modules).
    ///
    /// # Panics
    /// Panics if `gradient`, `model` and `graph` do not share one shape.
    pub fn apply_to_gradient(
        &self,
        gradient: &mut Array<f64, VecStorage<f64>, N>,
        model: &Array<f64, VecStorage<f64>, N>,
        graph: &GridGraph<N>,
    ) {
        let config = &self.config;
        if !config.is_active() {
            return;
        }
        if config.tikhonov_weight > 0.0 {
            let weight = config.tikhonov_weight;
            for_each_pair_mut(gradient.view_mut(), model.view(), |g, m| *g += weight * m);
        }
        if config.tv_weight > 0.0 {
            total_variation::add_tv_gradient(
                graph,
                gradient.view_mut(),
                model.view(),
                config.tv_weight,
                config.tv_epsilon,
            );
        }
        if config.smoothness_weight > 0.0 {
            smoothness::add_smoothness_gradient(
                graph,
                gradient.view_mut(),
                model.view(),
                config.smoothness_weight,
            );
        }
        if config.l1_weight > 0.0 {
            let weight = config.l1_weight;
            for_each_pair_mut(gradient.view_mut(), model.view(), |g, m| {
                *g += weight * m.signum();
            });
        }
    }
}
