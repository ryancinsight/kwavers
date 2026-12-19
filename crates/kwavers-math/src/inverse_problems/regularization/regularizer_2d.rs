//! `ModelRegularizer2D` — regularization on 2D spatial model arrays.

use super::{config::RegularizationConfig, ops::for_each_pair_mut, smoothness, total_variation};
use leto::Array2;

/// 2D Model Regularizer
///
/// Applies regularization to 2D model arrays (e.g., velocity models in 2D inversions).
#[derive(Debug)]
pub struct ModelRegularizer2D {
    config: RegularizationConfig,
}

impl ModelRegularizer2D {
    /// Create new 2D regularizer
    #[must_use]
    pub fn new(config: RegularizationConfig) -> Self {
        Self { config }
    }

    /// Apply regularization to 2D gradient
    pub fn apply_to_gradient(&self, gradient: &mut Array2<f64>, model: &Array2<f64>) {
        if !self.config.is_active() {
            return;
        }

        if self.config.tikhonov_weight > 0.0 {
            self.apply_tikhonov(gradient, model);
        }

        if self.config.tv_weight > 0.0 {
            self.apply_total_variation(gradient, model);
        }

        if self.config.smoothness_weight > 0.0 {
            self.apply_smoothness(gradient, model);
        }

        if self.config.l1_weight > 0.0 {
            self.apply_l1(gradient, model);
        }
    }

    fn apply_tikhonov(&self, gradient: &mut Array2<f64>, model: &Array2<f64>) {
        let weight = self.config.tikhonov_weight;
        for_each_pair_mut(gradient.view_mut(), model.view(), |g, m| *g += weight * m);
    }

    /// Add the smoothed total-variation gradient `λ·(−div(∇m/√(|∇m|² + ε)))`;
    /// see the shared, dimension-generic `total_variation` module.
    fn apply_total_variation(&self, gradient: &mut Array2<f64>, model: &Array2<f64>) {
        total_variation::add_tv_gradient(
            gradient.view_mut(),
            model.view(),
            self.config.tv_weight,
            self.config.tv_epsilon,
        );
    }

    /// Add the gradient `w·L·m` of the smoothness penalty `(w/2)·Σ|D⁺m|²`
    /// (Neumann boundary); see the shared, dimension-generic `smoothness` module.
    fn apply_smoothness(&self, gradient: &mut Array2<f64>, model: &Array2<f64>) {
        smoothness::add_smoothness_gradient(
            gradient.view_mut(),
            model.view(),
            self.config.smoothness_weight,
        );
    }

    fn apply_l1(&self, gradient: &mut Array2<f64>, model: &Array2<f64>) {
        let weight = self.config.l1_weight;
        for_each_pair_mut(gradient.view_mut(), model.view(), |g, m| {
            *g += weight * m.signum()
        });
    }
}
