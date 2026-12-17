//! `RegularizationConfig` — weights and parameters for all regularization strategies.

use kwavers_core::error::{KwaversError, KwaversResult};

/// Configuration for regularization
#[derive(Debug, Clone, Copy)]
pub struct RegularizationConfig {
    /// Tikhonov (L2) regularization weight
    pub tikhonov_weight: f64,
    /// Total variation regularization weight
    pub tv_weight: f64,
    /// Smoothness weight `w` of the first-order (H¹ seminorm) penalty
    /// `(w/2)·Σ|D⁺m|²` over unit-spaced forward differences, whose gradient
    /// is `w·L·m` with `L` the grid's graph Laplacian (Neumann edges)
    pub smoothness_weight: f64,
    /// L1 regularization weight (sparsity)
    pub l1_weight: f64,
    /// Depth weighting exponent (0 = none, typical: 2.0)
    pub depth_weighting_exponent: f64,
    /// TV smoothing parameter ε, added to the squared gradient norm:
    /// `√(|∇m|² + ε)` (Vogel 2002, eq. 8.4, β = ε)
    pub tv_epsilon: f64,
}

impl Default for RegularizationConfig {
    fn default() -> Self {
        Self {
            tikhonov_weight: 0.01,
            tv_weight: 0.0,
            smoothness_weight: 0.0,
            l1_weight: 0.0,
            depth_weighting_exponent: 0.0,
            tv_epsilon: 1e-8,
        }
    }
}

impl RegularizationConfig {
    /// Create new configuration with no regularization
    #[must_use]
    pub fn none() -> Self {
        Self {
            tikhonov_weight: 0.0,
            tv_weight: 0.0,
            smoothness_weight: 0.0,
            l1_weight: 0.0,
            depth_weighting_exponent: 0.0,
            tv_epsilon: 1e-8,
        }
    }

    /// Enable Tikhonov (L2) regularization
    #[must_use]
    pub fn with_tikhonov(mut self, weight: f64) -> Self {
        self.tikhonov_weight = weight;
        self
    }

    /// Enable Total Variation regularization
    #[must_use]
    pub fn with_tv(mut self, weight: f64) -> Self {
        self.tv_weight = weight;
        self
    }

    /// Set the TV smoothing parameter ε in `√(|∇m|² + ε)`
    #[must_use]
    pub fn with_tv_epsilon(mut self, epsilon: f64) -> Self {
        self.tv_epsilon = epsilon;
        self
    }

    /// Enable smoothness regularization
    #[must_use]
    pub fn with_smoothness(mut self, weight: f64) -> Self {
        self.smoothness_weight = weight;
        self
    }

    /// Enable L1 (Lasso) regularization
    #[must_use]
    pub fn with_l1(mut self, weight: f64) -> Self {
        self.l1_weight = weight;
        self
    }

    /// Enable depth weighting
    #[must_use]
    pub fn with_depth_weighting(mut self, exponent: f64) -> Self {
        self.depth_weighting_exponent = exponent;
        self
    }

    /// Check that every penalty weight is finite.
    ///
    /// The penalties read a weight through `max(0.0)` or `> 0.0`, and both
    /// treat NaN as zero, so a NaN weight would otherwise drop its penalty
    /// without a word.
    ///
    /// # Errors
    /// Returns `KwaversError::InvalidInput` naming the first Tikhonov, TV,
    /// smoothness or L1 weight that is NaN or infinite.
    pub fn validate(&self) -> KwaversResult<()> {
        let weights = [
            ("Tikhonov", self.tikhonov_weight),
            ("TV", self.tv_weight),
            ("smoothness", self.smoothness_weight),
            ("L1", self.l1_weight),
        ];
        match weights.iter().find(|(_, weight)| !weight.is_finite()) {
            Some((name, weight)) => Err(KwaversError::InvalidInput(format!(
                "{name} regularization weight must be finite, got {weight}"
            ))),
            None => Ok(()),
        }
    }

    /// Check if any regularization is active
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.tikhonov_weight > 0.0
            || self.tv_weight > 0.0
            || self.smoothness_weight > 0.0
            || self.l1_weight > 0.0
    }
}
