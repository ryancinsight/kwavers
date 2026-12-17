//! Forward-backward regularized SIRT/ART step (kwavers#1386).
//!
//! The data step `x_data = x − λ·g_data` is preconditioned gradient descent
//! on `½‖A·x − b‖²_R` for SIRT (`g_data = C·Aᵀ·R·(A·x − b)`; Gregor &
//! Fessler 2015, IEEE TCI 1(1):44–55, §II). Each iteration then takes
//!
//! ```text
//! x⁺ = prox_{λ·g}( x − λ·(g_data + w_s·L·x) )
//! ```
//!
//! (Combettes & Wajs 2005, Multiscale Model. Simul. 4(4):1168, eq. 3.6):
//! the smoothness penalty `(w_s/2)·Σ|D⁺x|²` is the only smooth penalty and is
//! descended at the iterate; Tikhonov, L1 and TV form `g` and act through
//! their proximal operators, so they converge for any weight. The forward
//! step is stable for `λ·(1 + 4d·w_s) < 2` (`ρ(C·Aᵀ·R·A) ≤ 1`, `ρ(L) < 4d`).

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::inverse_problems::{ModelRegularizer3D, RegularizationConfig};
use leto::{Array1, Array3};

use super::reconstructor::SirtReconstructor;
use crate::inverse::reconstruction::photoacoustic::tv_proximal;

impl SirtReconstructor {
    /// Reject regularizations the forward-backward step cannot solve.
    ///
    /// # Errors
    /// Returns `Err` when TV and L1 are combined (the proximal operator of
    /// their sum has no closed form for isotropic TV, and applying the two
    /// in turn is not that operator), or when the smoothness weight breaks
    /// the forward-step bound `λ·(1 + 4d·w_s) < 2`, `d` the active axes.
    pub(super) fn validate_regularization(
        regularization: &RegularizationConfig,
        step: f64,
        grid_size: (usize, usize, usize),
    ) -> KwaversResult<()> {
        if regularization.tv_weight > 0.0 && regularization.l1_weight > 0.0 {
            return Err(KwaversError::InvalidInput(
                "SIRT cannot combine TV and L1 regularization: their joint proximal \
                 operator has no closed form; use one of them"
                    .to_owned(),
            ));
        }
        let shape = [grid_size.0, grid_size.1, grid_size.2];
        let bound = step * (1.0 + regularization.smoothness_lipschitz(&shape));
        if bound.is_nan() || bound >= 2.0 {
            return Err(KwaversError::InvalidInput(format!(
                "SIRT smoothness weight {} needs relaxation·(1 + 4d·w) < 2 with d = {} \
                 active axes (got {bound})",
                regularization.smoothness_weight,
                shape.iter().filter(|&&len| len > 1).count(),
            )));
        }
        Ok(())
    }

    /// One forward-backward step from `previous` (`x`), given the data step
    /// `data_step` (`x − λ·g_data`); see the module docs.
    ///
    /// Tikhonov composes exactly with the other proximal operator:
    /// `prox_{λ(φ + t/2‖·‖²)}(v) = prox_{s·φ}(v/(1 + λt))`, `s = λ/(1 + λt)`
    /// (Parikh & Boyd 2014, Found. Trends Optim. 1(3), §2.2). TV uses the
    /// photoacoustic solver's gap-certified dual ROF solver over all three
    /// axes (exact TV, so `tv_epsilon` does not apply), warm-started from
    /// the previous iteration's dual.
    ///
    /// # Errors
    /// Returns `Err` if the TV proximal objective is not finite.
    pub(super) fn regularized_step(
        &self,
        smoothness: &ModelRegularizer3D,
        previous: &Array1<f64>,
        data_step: &Array1<f64>,
        grid_size: (usize, usize, usize),
        tv_dual: &mut Vec<[f64; 3]>,
    ) -> KwaversResult<Array1<f64>> {
        let step = self.config.relaxation_factor;
        let regularization = &self.config.regularization;
        let mut forward = data_step.clone();
        if regularization.smoothness_weight > 0.0 {
            let mut penalty = Array3::zeros(grid_size);
            smoothness.apply_to_gradient(&mut penalty, &Self::reshape_to_3d(previous, grid_size));
            let penalty = Self::reshape_to_1d(&penalty);
            for (value, &gradient) in forward.iter_mut().zip(penalty.iter()) {
                *value = step.mul_add(-gradient, *value);
            }
        }
        if regularization.tv_weight > 0.0 {
            let scale = regularization.tikhonov_scale(step);
            let shape = [grid_size.0, grid_size.1, grid_size.2];
            let weight = step * scale * regularization.tv_weight;
            tv_proximal(&forward.mapv(|value| value * scale), weight, shape, tv_dual)
        } else {
            Ok(forward.mapv(|value| regularization.separable_proximal(value, step)))
        }
    }

    /// Fixed-point test of the regularized iteration: the proximal-gradient
    /// mapping `‖x⁺ − x‖/λ`, zero exactly at a minimiser (Beck 2017,
    /// *First-Order Methods in Optimization*, §10.3), relative to `‖x⁺‖`.
    /// The data residual is not a stopping test once a penalty is active:
    /// it vanishes at the unregularized `x = b`, not at the solution.
    ///
    /// # Errors
    /// Returns `Err` if the update is not finite.
    pub(super) fn fixed_point_converged(
        &self,
        previous: &Array1<f64>,
        next: &Array1<f64>,
    ) -> KwaversResult<bool> {
        let change = previous
            .iter()
            .zip(next.iter())
            .fold(0.0_f64, |norm, (&a, &b)| norm.hypot(b - a))
            / self.config.relaxation_factor;
        let norm = next.iter().fold(0.0_f64, |norm, &value| norm.hypot(value));
        if !change.is_finite() || !norm.is_finite() {
            return Err(KwaversError::InvalidInput(
                "regularized SIRT/ART update is not representable".to_owned(),
            ));
        }
        Ok(change <= self.config.tolerance * norm)
    }
}
