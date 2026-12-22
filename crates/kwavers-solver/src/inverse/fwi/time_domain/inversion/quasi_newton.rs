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

use super::super::search::{
    admissible, armijo_backtrack, full_gradient_search, strong_wolfe, AcceptedStep, SearchStart,
};
use super::super::{geometry::FwiGeometry, FwiEngine, FwiProcessor, LbfgsSearch, MisfitType};
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;
use leto::Array3;
use leto_ops::application::optimization::LbfgsMemory;

/// Trials per L-BFGS direction, including the initial candidate.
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
        self.invert_lbfgs_with_search(
            observed_data,
            initial_model,
            geometry,
            grid,
            memory,
            LbfgsSearch::Armijo,
        )
    }

    /// Run [`Self::invert_lbfgs`] with an explicit line search. Strong Wolfe
    /// uses exact reduced gradients for both secants and trial derivatives.
    /// In that mode `tolerance` is the relative infinity-norm tolerance on
    /// the free gradient. A small change of objective cannot stop the run.
    /// If a velocity bound prevents curvature satisfaction, the search can
    /// stall. It never silently substitutes an Armijo-only step.
    ///
    /// # Errors
    /// Returns the errors of [`Self::invert_lbfgs`] and rejects strong Wolfe
    /// with an approximate adjoint, a band filter or a non-L2 misfit.
    pub fn invert_lbfgs_with_search(
        &self,
        observed_data: &leto::Array2<f64>,
        initial_model: &Array3<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
        memory: usize,
        policy: LbfgsSearch,
    ) -> KwaversResult<Array3<f64>> {
        let wolfe = policy == LbfgsSearch::StrongWolfe;
        if wolfe
            && (!matches!(self.engine, FwiEngine::SecondOrderSelfAdjoint)
                || !matches!(self.misfit_type, MisfitType::L2Norm)
                || self.band_limit_hz.is_some())
        {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "strong Wolfe requires full-band self-adjoint L2 or PWLS".to_owned(),
                },
            ));
        }
        if wolfe && !(0.0..1.0).contains(&self.parameters.tolerance) {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "strong Wolfe gradient tolerance must be in [0, 1)".to_owned(),
                },
            ));
        }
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

        let evaluate = |trial: &Array3<f64>| -> KwaversResult<Iteration> {
            if !wolfe {
                let pass =
                    self.objective_and_gradient(trial, observed_data, geometry, grid, &priors)?;
                return Ok(Iteration {
                    objective: pass.objective,
                    gradient: pass.gradient,
                    smoothed: Some(pass.preconditioned),
                });
            }
            // Avoid allocating a smoothed field at each Wolfe trial. Only
            // the exact gradient is used for the secants and derivatives.
            let (misfit, mut gradient) =
                self.forward_misfit_raw_gradient(trial, observed_data, geometry, grid)?;
            priors.add_gradient(&mut gradient, trial);
            // The exact adjoint mutes pressure sources. Restrict the
            // prior to the same free variables.
            if let Some(mask) = &geometry.source.p_mask {
                for (g, &source) in gradient.iter_mut().zip(mask.iter()) {
                    if source > 0.5 {
                        *g = 0.0;
                    }
                }
            }
            Ok(Iteration {
                objective: misfit + priors.energy(trial),
                gradient,
                smoothed: None,
            })
        };
        let mut pass = evaluate(&model)?;
        let mut g = pass.vector();

        // The smoother can annihilate a nonstationary mode. Only the
        // full gradient can establish relative stationarity, even when
        // the self-adjoint source scaling makes its magnitude tiny.
        let g0_inf = gradient_norm(&pass.gradient)?;
        let gradient_tolerance = if wolfe {
            self.parameters.tolerance
        } else {
            1e-8
        };
        for iteration in 0..self.parameters.max_iterations {
            let g_inf = gradient_norm(&pass.gradient)?;
            if g_inf <= gradient_tolerance * g0_inf {
                log::info!("FWI(L-BFGS) iter {iteration}: gradient tolerance met");
                break;
            }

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
            let mut accepted_pass = None;
            let accepted = search_with_restart(
                &start,
                &mut mem,
                memory,
                &g,
                self.parameters.step_size,
                |direction, step| {
                    if wolfe {
                        let result = strong_wolfe(&start, direction, step, MAX_LINE_SEARCH, |m| {
                            admissible(evaluate(m))
                        })?;
                        return Ok(result.map(|(trial, next)| {
                            accepted_pass = Some(next);
                            trial
                        }));
                    }
                    armijo_backtrack(
                        &start,
                        direction,
                        step,
                        MAX_LINE_SEARCH,
                        &Self::apply_model_constraints,
                        &mut objective,
                    )
                },
            )?;
            let Some(accepted) = accepted else {
                log::info!(
                    "FWI(L-BFGS) stalled at iter {iteration}: line search found no descent \
                     (Φ={:.6e})",
                    pass.objective
                );
                break;
            };

            // Wolfe already paid for the accepted gradient.
            let new_pass = match accepted_pass {
                Some(next) => next,
                None => evaluate(&accepted.model)?,
            };
            let g_new = new_pass.vector();

            // s = xₖ₊₁ − xₖ,  y = gₖ₊₁ − gₖ.
            let s: Vec<f64> = accepted
                .model
                .iter()
                .zip(model.iter())
                .map(|(&a, &b)| a - b)
                .collect();
            let y: Vec<f64> = g_new.iter().zip(&g).map(|(&a, &b)| a - b).collect();
            mem.push(s, y);

            let relative_change = (pass.objective - new_pass.objective).abs()
                / pass.objective.abs().max(f64::MIN_POSITIVE);
            log::info!(
                "FWI(L-BFGS) iter {iteration}: Φ={:.6e} step={:.6e} ‖g‖∞={g_inf:.3e}",
                pass.objective,
                accepted.step
            );

            model = accepted.model;
            g = g_new;
            pass = new_pass;

            if !wolfe && relative_change < self.parameters.tolerance {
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

/// Wolfe trials need only the exact gradient. Armijo can additionally
/// supply a smoothed proposal without changing the acceptance slope.
pub(in crate::inverse::fwi::time_domain) struct Iteration {
    pub objective: f64,
    pub gradient: Array3<f64>,
    pub smoothed: Option<Array3<f64>>,
}

impl Iteration {
    fn vector(&self) -> Vec<f64> {
        self.smoothed
            .as_ref()
            .unwrap_or(&self.gradient)
            .iter()
            .copied()
            .collect()
    }
}

/// Try Leto's proposal only if it descends the *full* objective. A
/// rejected proposal retires every old secant before the one allowed
/// steepest retry. Only an accepted displacement can start a new history.
fn search_with_restart(
    start: &SearchStart<'_>,
    history: &mut LbfgsMemory,
    capacity: usize,
    g: &[f64],
    initial_step: f64,
    mut search: impl FnMut(&Array3<f64>, f64) -> KwaversResult<Option<AcceptedStep>>,
) -> KwaversResult<Option<AcceptedStep>> {
    let mut direction = history.direction(g);
    let slope = start
        .gradient
        .iter()
        .zip(&direction)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    if slope.is_finite() && slope < 0.0 {
        let step = if history.is_empty() {
            initial_step / g.iter().fold(0.0_f64, |a, x| a.max(x.abs()))
        } else {
            1.0
        };
        // Leto returns d for m + αd. The projected search subtracts αp.
        for x in &mut direction {
            *x = -*x;
        }
        let ascent = reshape(start.model.shape(), direction)?;
        if let Some(accepted) = search(&ascent, step)? {
            return Ok(Some(accepted));
        }
    }
    // leto-ops 0.52 has no in-place reset. Rebuild only on failure.
    *history = LbfgsMemory::new(capacity);
    full_gradient_search(start, |gradient| search(gradient, initial_step))
}

/// `values` as a model of shape `dim`.
fn reshape(dim: [usize; 3], values: Vec<f64>) -> KwaversResult<Array3<f64>> {
    Array3::from_shape_vec(dim, values).map_err(|e| {
        KwaversError::Validation(ValidationError::ConstraintViolation {
            message: format!("L-BFGS model reshape failed: {e}"),
        })
    })
}

fn gradient_norm(gradient: &Array3<f64>) -> KwaversResult<f64> {
    let mut norm = 0.0_f64;
    for &value in gradient.iter() {
        if !value.is_finite() {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "non-finite L-BFGS objective gradient".to_owned(),
                },
            ));
        }
        norm = norm.max(value.abs());
    }
    Ok(norm)
}

#[cfg(test)]
#[path = "restart_tests.rs"]
mod tests;
