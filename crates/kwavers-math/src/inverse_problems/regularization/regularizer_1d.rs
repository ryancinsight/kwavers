//! `ModelRegularizer1D` — regularization on 1D vector models.

use super::{config::RegularizationConfig, ops::for_each_pair_mut, smoothness};
use leto::Array1;

/// 1D Regularizer for vector models
#[derive(Debug)]
pub struct ModelRegularizer1D {
    config: RegularizationConfig,
}

impl ModelRegularizer1D {
    /// Create new 1D regularizer
    #[must_use]
    pub fn new(config: RegularizationConfig) -> Self {
        Self { config }
    }

    /// Apply regularization to 1D gradient
    pub fn apply_to_gradient(&self, gradient: &mut Array1<f64>, model: &Array1<f64>) {
        if !self.config.is_active() {
            return;
        }

        if self.config.tikhonov_weight > 0.0 {
            self.apply_tikhonov(gradient, model);
        }

        if self.config.smoothness_weight > 0.0 {
            self.apply_smoothness(gradient, model);
        }

        if self.config.l1_weight > 0.0 {
            self.apply_l1(gradient, model);
        }
    }

    fn apply_tikhonov(&self, gradient: &mut Array1<f64>, model: &Array1<f64>) {
        let weight = self.config.tikhonov_weight;
        for_each_pair_mut(gradient.view_mut(), model.view(), |g, m| *g += weight * m);
    }

    /// Add the gradient `w·L·m` of the smoothness penalty `(w/2)·Σ|D⁺m|²`
    /// (Neumann boundary); see the shared, dimension-generic `smoothness` module.
    fn apply_smoothness(&self, gradient: &mut Array1<f64>, model: &Array1<f64>) {
        smoothness::add_smoothness_gradient(
            gradient.view_mut(),
            model.view(),
            self.config.smoothness_weight,
        );
    }

    fn apply_l1(&self, gradient: &mut Array1<f64>, model: &Array1<f64>) {
        let weight = self.config.l1_weight;
        for_each_pair_mut(gradient.view_mut(), model.view(), |g, m| {
            *g += weight * m.signum()
        });
    }
}
