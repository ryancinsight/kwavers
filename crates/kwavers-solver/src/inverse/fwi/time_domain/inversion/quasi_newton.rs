//! Quasi-Newton (L-BFGS) full-waveform-inversion driver.
//!
//! Replaces the steepest-descent search direction of [`FwiProcessor::invert`]
//! with the limited-memory BFGS direction `d = −H·g`, where the implicit
//! inverse-Hessian `H` is reconstructed from the last `m` model/gradient
//! correction pairs by the Nocedal two-loop recursion. The recursion itself is
//! the canonical [`LbfgsMemory`] from
//! `leto_ops::application::optimization` (provider SSOT); this module owns
//! only the FWI-specific glue: flattening the 3-D model, running the
//! forward+adjoint gradient pass, and the shared projected Armijo line search
//! on the full objective `Φ = J + R` (`search`).
//!
//! L-BFGS gives super-linear convergence near the minimiser and conditions the
//! gradient by the (approximate) inverse Hessian, which mitigates the geometric
//! spreading / illumination imbalance that slows raw gradient descent in FWI
//! (Métivier & Brossier 2016; Nocedal & Wright 2006 §7.2).
//!
//! # References
//! - Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.), Alg. 7.4–7.5.
//! - Métivier, L., & Brossier, R. (2016). "The SEISCOPE optimization toolbox."
//!   *Geophysics*, 81(2), F1–F15.

use super::super::search::{admissible, armijo_backtrack, SearchStart};
use super::super::{geometry::FwiGeometry, FwiProcessor};
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;
use kwavers_math::linear_algebra::NumericOps;
use leto::Array3;
use leto_ops::application::optimization::LbfgsMemory;

/// Maximum Armijo backtracking halvings per outer L-BFGS iteration.
const MAX_LINE_SEARCH: usize = 12;

impl FwiProcessor {
    /// Perform Full Waveform Inversion with the L-BFGS quasi-Newton update.
    ///
    /// Single-source variant of [`Self::invert`] that uses the limited-memory
    /// BFGS search direction instead of normalized steepest descent. Keeps
    /// `memory` correction pairs (8–20 is typical; larger `m` improves the
    /// Hessian approximation at higher memory cost). The misfit functional,
    /// regularization, model constraints, and convergence/tolerance contract are
    /// identical to [`Self::invert`].
    ///
    /// The gradient used to drive L-BFGS is the **un-normalized** smoothed,
    /// regularized reduced gradient `g = +∂Φ/∂c` from
    /// `Self::objective_and_gradient`: the curvature pairs `(s, y = Δg)` must
    /// retain physical scaling for the inverse-Hessian estimate `γ = sᵀy/yᵀy`
    /// to be meaningful. The first iteration (empty memory ⇒ steepest descent
    /// direction `−g`) is scaled by `parameters.step_size / ‖g‖∞` so its model
    /// change matches the steepest-descent driver; subsequent iterations try a
    /// unit step first, as the two-loop recursion already carries the units.
    /// # Errors
    /// - Returns [`crate::KwaversError::Validation`] if the geometry is invalid or
    ///   `nt < 3`.
    /// - Propagates any [`crate::KwaversError`] from the forward/adjoint solve, the
    ///   misfit evaluation, or regularization.
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn invert_lbfgs(
        &self,
        observed_data: &leto::Array2<f64>,
        initial_model: &Array3<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
        memory: usize,
    ) -> KwaversResult<Array3<f64>> {
        geometry.validate(grid, self.parameters.nt)?;
        if self.parameters.nt < 3 {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "FWI requires at least 3 time samples to form a second derivative"
                        .to_owned(),
                },
            ));
        }

        let dim = initial_model.shape();
        let mut model = initial_model.clone();
        Self::apply_model_constraints(&mut model);
        // L-BFGS uses a constant prior weight (dtv_scale = 1.0): an iteration-
        // varying regularizer would corrupt the secant curvature pairs (s, y=Δg).
        let priors = self.priors(dim, 1.0, None, [grid.dx, grid.dy, grid.dz])?;

        let mut mem = LbfgsMemory::new(memory);

        // Initial objective Φ = J + R and gradients at the (constrained)
        // starting model. `g` (smoothed misfit gradient + ∇R) drives the
        // two-loop recursion; `pass.gradient` (∇Φ) gives the line search's
        // directional derivative.
        let mut pass =
            self.objective_and_gradient(&model, observed_data, geometry, grid, &priors)?;
        let mut g: Vec<f64> = pass.preconditioned.iter().copied().collect();

        // Convergence is judged RELATIVE to the initial gradient norm: the FWI
        // gradient magnitude is problem-scale-dependent (e.g. the self-adjoint
        // engine's dt²·ρc² source injection yields ‖g‖∞ ~ 1e-18 for unit-amplitude
        // data), so an absolute floor would falsely report "zero gradient" and
        // stall immediately. A finite, strictly-positive `g0_inf` is guaranteed by
        // the non-stationary-start check below.
        let g0_inf = inf_norm(&g);
        const GRAD_REL_TOL: f64 = 1e-8;
        if g0_inf <= f64::MIN_POSITIVE {
            log::info!("FWI(L-BFGS): initial gradient is identically zero, stopping");
            return Ok(model);
        }

        for iteration in 0..self.parameters.max_iterations {
            let g_inf = inf_norm(&g);
            if g_inf <= GRAD_REL_TOL * g0_inf {
                log::info!(
                    "FWI(L-BFGS) iter {iteration}: gradient reduced below {GRAD_REL_TOL:e}·‖g₀‖∞, stopping"
                );
                break;
            }

            // Search direction d = −H·g (steepest descent on the first step).
            let dir = mem.direction(&g);
            let gd = f64::dot_product(&g, &dir)
                .expect("invariant: a direction has the gradient's length");
            // directional derivative; < 0 for a descent dir
            if gd >= 0.0 {
                log::info!(
                    "FWI(L-BFGS) iter {iteration}: non-descent direction (gᵀd={gd:.3e}); stopping"
                );
                break;
            }

            // First iteration: scale the steepest step to the configured step
            // size; afterwards the L-BFGS scaling carries the units → try α = 1.
            let step = if mem.is_empty() {
                (self.parameters.step_size / g_inf).max(f64::MIN_POSITIVE)
            } else {
                1.0
            };

            // Projected Armijo on Φ along P(m + α·d) (see `search`). A trial the
            // forward solver cannot integrate is a *bad step*, not a failed
            // inversion: `apply_model_constraints` clamps to a broad physical
            // range (750–6000 m/s), far wider than the range any single `dt` is
            // CFL-stable for, so a large first step can outrun the time step.
            // Such a trial has an infinite objective and is halved (KW-FWI-082);
            // a shape mismatch or a numerical fault still propagates.
            let ascent = reshape(dim, dir.iter().map(|d| -d).collect())?;
            let start = SearchStart {
                model: &model,
                objective: pass.objective,
                gradient: &pass.gradient,
            };
            let mut objective = |trial: &Array3<f64>| {
                let misfit =
                    admissible(self.compute_objective(trial, observed_data, geometry, grid))?;
                Ok(misfit.map(|j| j + priors.energy(trial)))
            };
            let accepted = armijo_backtrack(
                &start,
                &ascent,
                step,
                MAX_LINE_SEARCH,
                &Self::apply_model_constraints,
                &mut objective,
            )?;
            let Some(accepted) = accepted else {
                log::info!(
                    "FWI(L-BFGS) stalled at iter {iteration}: line search found no descent \
                     (Φ={:.6e})",
                    pass.objective
                );
                break;
            };

            // Recompute the gradient at the accepted model to form the curvature
            // pair and to drive the next iteration.
            let new_pass = self.objective_and_gradient(
                &accepted.model,
                observed_data,
                geometry,
                grid,
                &priors,
            )?;
            let g_new: Vec<f64> = new_pass.preconditioned.iter().copied().collect();

            // s = xₖ₊₁ − xₖ,  y = ∇Jₖ₊₁ − ∇Jₖ.
            let s: Vec<f64> = accepted
                .model
                .iter()
                .zip(model.iter())
                .map(|(&a, &b)| a - b)
                .collect();
            let y: Vec<f64> = g_new.iter().zip(&g).map(|(&a, &b)| a - b).collect();
            mem.push(s, y);

            let relative_change =
                (pass.objective - new_pass.objective).abs() / pass.objective.max(f64::EPSILON);
            log::info!(
                "FWI(L-BFGS) iter {iteration}: Φ={:.6e} step={:.6e} ‖g‖∞={g_inf:.3e}",
                pass.objective,
                accepted.step
            );

            model = accepted.model;
            g = g_new;
            pass = new_pass;

            if relative_change < self.parameters.tolerance {
                log::info!(
                    "FWI(L-BFGS) converged after {iteration} iterations with objective: \
                     {:.6e}",
                    pass.objective
                );
                break;
            }
        }

        Ok(model)
    }
}

/// `values` as a model of shape `dim`.
fn reshape(dim: [usize; 3], values: Vec<f64>) -> KwaversResult<Array3<f64>> {
    Array3::from_shape_vec(dim, values).map_err(|e| {
        KwaversError::Validation(ValidationError::ConstraintViolation {
            message: format!("L-BFGS model reshape failed: {e}"),
        })
    })
}

#[inline]
fn inf_norm(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, &x| m.max(x.abs()))
}
