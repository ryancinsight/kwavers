//! Projected Armijo line search on the full FWI objective, and the
//! joint-objective helpers.
//!
//! # Objective
//!
//! Every time-domain driver descends `Φ(m) = J(m) + R(m)`, the data misfit
//! plus the active priors (`super::priors`), and its gradient is
//! `∇J + ∇R`. The line search therefore evaluates the same `Φ`: the misfit
//! of a forward solve at the trial model plus the prior energy on the same
//! graphs, mask, spacing and FDTV scale as the gradient (kwavers#1876
//! item 3; before it compared misfits alone, so it could accept a step that
//! raised `Φ`).
//!
//! # Sufficient decrease along the projection arc
//!
//! The update is projected (`P`: the velocity clamp, or the masked drivers'
//! frozen reference and brain bounds), so a trial is `m(α) = P(m − α·p)`
//! for a search direction `p`. Backtracking from `α₀` by halving, the first
//! `α` with
//!
//! ```text
//! σ(α) = ⟨∇Φ(m), m(α) − m⟩ < 0   and   Φ(m(α)) ≤ Φ(m) + c₁·σ(α)
//! ```
//!
//! is accepted: the Armijo condition (Nocedal & Wright 2006, eq. 3.4 and
//! Alg. 3.1) with the directional derivative of the projected step, the
//! Armijo rule along the projection arc (Bertsekas 1999, *Nonlinear
//! Programming*, 2nd ed., §2.3). `σ` is the exact first-order change of
//! `Φ` along the step actually taken, so it also covers a step that the
//! projection bends or shortens. A trial is evaluated only when `σ < 0`,
//! and one the forward solver rejects as inadmissible (a validation error,
//! e.g. a CFL violation) is an infinite objective: halve and go on.
//!
//! The steepest-descent drivers search along the smoothed (preconditioned)
//! gradient first. The 3×3 box smoother has eigenvalues down to −1/3, so
//! that direction is not always a descent direction of `Φ`; when it yields
//! no step, they search once more along `−∇Φ` (normalized), a descent
//! direction by construction, and otherwise report failure (`None`). The
//! former fallback, `m + α·g`, moved *up* the gradient (`g = +∂Φ/∂m`, sign
//! checked by `tests::gradient`) and undid the smoothing prior.
//!
//! Only backtracking Armijo is offered: the strong Wolfe curvature
//! condition needs `∇Φ` at every trial, one adjoint solve per trial on top
//! of the forward solve that Armijo needs.

use super::{geometry::FwiGeometry, FwiProcessor};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::{Array2, Array3};
use moirai_parallel::{for_each_chunk_mut_enumerated_with, map_collect_with, Adaptive};

const TRIAL_MODEL_CHUNK_LEN: usize = 4096;

/// Armijo sufficient-decrease constant `c₁ ∈ (0, 1)` (Nocedal & Wright
/// 2006, §3.1: `c₁ = 1e-4` is the usual choice).
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
pub(super) const ARMIJO_C1: f64 = 1e-4;

/// The iterate a line search starts from.
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
pub(super) struct SearchStart<'a> {
    /// The current (projected) model `m`.
    pub model: &'a Array3<f64>,
    /// `Φ(m)`, the full objective at `m`.
    pub objective: f64,
    /// `∇Φ(m)`, for the directional derivative `σ(α)`.
    pub gradient: &'a Array3<f64>,
}

/// An accepted step: the projected trial model, `Φ` there, and `α`.
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
#[derive(Debug)]
pub(super) struct AcceptedStep {
    /// `m(α) = P(m − α·p)`.
    pub model: Array3<f64>,
    /// `Φ(m(α))`.
    pub objective: f64,
    /// The accepted `α`.
    pub step: f64,
}

/// The full objective at a trial model, `None` if it is inadmissible.
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
pub(super) type TrialObjective<'a> = dyn FnMut(&Array3<f64>) -> KwaversResult<Option<f64>> + 'a;

fn write_trial_model(
    test_model: &mut Array3<f64>,
    model: &Array3<f64>,
    gradient: &Array3<f64>,
    gradient_scale: f64,
) {
    debug_assert_eq!(test_model.shape(), model.shape());
    debug_assert_eq!(test_model.shape(), gradient.shape());
    let [_, ny, nz] = model.shape();
    let values = test_model
        .as_slice_mut()
        .expect("invariant: Array3::zeros trial model has contiguous storage");
    for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
        values,
        TRIAL_MODEL_CHUNK_LEN,
        |chunk_index, chunk| {
            let base = chunk_index * TRIAL_MODEL_CHUNK_LEN;
            for (offset, target) in chunk.iter_mut().enumerate() {
                let linear = base + offset;
                let k = linear % nz;
                let j = (linear / nz) % ny;
                let i = linear / (ny * nz);
                *target = gradient[[i, j, k]].mul_add(gradient_scale, model[[i, j, k]]);
            }
        },
    );
}

/// `⟨gradient, trial − model⟩`, the first-order change of the objective
/// along the projected step.
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
fn projected_slope(gradient: &Array3<f64>, trial: &Array3<f64>, model: &Array3<f64>) -> f64 {
    gradient
        .iter()
        .zip(trial.iter().zip(model.iter()))
        .map(|(g, (t, m))| g * (t - m))
        .sum()
}

/// Backtracking Armijo search along the projection arc `P(m − α·p)`,
/// `α = initial_step·2⁻ᵏ` for `k < max_trials`; see the module docs.
///
/// # Errors
/// Propagates a non-validation error of `objective`.
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
pub(super) fn armijo_backtrack(
    start: &SearchStart<'_>,
    direction: &Array3<f64>,
    initial_step: f64,
    max_trials: usize,
    project: &dyn Fn(&mut Array3<f64>),
    objective: &mut TrialObjective<'_>,
) -> KwaversResult<Option<AcceptedStep>> {
    let mut trial = Array3::<f64>::zeros(start.model.shape());
    let mut step = initial_step;
    for _ in 0..max_trials {
        write_trial_model(&mut trial, start.model, direction, -step);
        project(&mut trial);
        let slope = projected_slope(start.gradient, &trial, start.model);
        if slope < 0.0 {
            if let Some(value) = objective(&trial)? {
                if value <= ARMIJO_C1.mul_add(slope, start.objective) {
                    return Ok(Some(AcceptedStep {
                        model: trial,
                        objective: value,
                        step,
                    }));
                }
            }
        }
        step *= 0.5;
    }
    Ok(None)
}

/// The steepest-descent search: along the preconditioned direction, then
/// along `−∇Φ/‖∇Φ‖∞` (see the module docs).
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
fn steepest_descent_search(
    start: &SearchStart<'_>,
    preconditioned: &Array3<f64>,
    initial_step: f64,
    max_trials: usize,
    project: &dyn Fn(&mut Array3<f64>),
    objective: &mut TrialObjective<'_>,
) -> KwaversResult<Option<AcceptedStep>> {
    let accepted = armijo_backtrack(
        start,
        preconditioned,
        initial_step,
        max_trials,
        project,
        objective,
    )?;
    if accepted.is_some() {
        return Ok(accepted);
    }
    let g_max = start.gradient.iter().fold(0.0_f64, |a, &g| a.max(g.abs()));
    if !(g_max > f64::MIN_POSITIVE && g_max.is_finite()) {
        return Ok(None);
    }
    let steepest = start.gradient / g_max;
    let accepted = armijo_backtrack(
        start,
        &steepest,
        initial_step,
        max_trials,
        project,
        objective,
    )?;
    if accepted.is_some() {
        log::info!(
            "FWI line search: the smoothed direction gave no sufficient decrease of the \
             full objective; took a steepest-descent step along −∇Φ"
        );
    }
    Ok(accepted)
}

/// `Some(value)`, or `None` for a trial the forward solver rejects as
/// inadmissible (a validation error, e.g. CFL): an infinite objective.
#[allow(dead_code, reason = "the drivers use it from the switch-over on")]
pub(super) fn admissible(result: KwaversResult<f64>) -> KwaversResult<Option<f64>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(KwaversError::Validation(reason)) => {
            log::debug!("FWI line search: rejecting inadmissible trial ({reason}); backtracking");
            Ok(None)
        }
        Err(other) => Err(other),
    }
}

impl FwiProcessor {
    /// Compute the model objective by running a sensor-only forward simulation.
    ///
    /// Calls `forward_model_sensor_only` — no pressure-history `Array4` is
    /// allocated.  Peak memory ~55 MB per call; safe to call from the Atlas
    /// execution provider.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn compute_objective(
        &self,
        model: &Array3<f64>,
        observed_data: &Array2<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
    ) -> KwaversResult<f64> {
        let synthetic_data = self.forward_model_sensor_only(model, geometry, grid)?;
        self.compute_misfit_objective(observed_data, &synthetic_data)
    }

    /// Evaluate the joint objective `J = Σᵢ Jᵢ(model)` across all shots.
    ///
    /// Shots are independent: each forward model reads `model` and `grid`
    /// immutably, so the loop runs through the Atlas execution provider.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn compute_joint_objective(
        &self,
        model: &Array3<f64>,
        shots: &[(FwiGeometry, Array2<f64>)],
        grid: &Grid,
    ) -> KwaversResult<f64> {
        let results: Vec<KwaversResult<f64>> =
            map_collect_with::<Adaptive, _, _, _>(shots, |(geometry, observed_data)| {
                self.compute_objective(model, observed_data, geometry, grid)
            });
        let mut total = 0.0_f64;
        for result in results {
            total += result?;
        }
        Ok(total)
    }

    /// Line search for optimal step size (single-source).
    ///
    /// Uses the Armijo sufficient-decrease condition with `c1 = 0`: any trial
    /// step that strictly reduces the objective is accepted.
    ///
    /// Reference: Nocedal & Wright (2006) §3.1, Condition (3.6a) with c₁ → 0.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn line_search(
        &self,
        model: &Array3<f64>,
        gradient: &Array3<f64>,
        observed_data: &Array2<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
    ) -> KwaversResult<f64> {
        let mut step_size = self.parameters.step_size;
        let max_iter = 10;

        let current_objective = self.compute_objective(model, observed_data, geometry, grid)?;

        let mut test_model = Array3::<f64>::zeros(model.shape());

        for _ in 0..max_iter {
            let s = step_size;
            write_trial_model(&mut test_model, model, gradient, -s);
            let test_objective =
                self.compute_objective(&test_model, observed_data, geometry, grid)?;

            if test_objective < current_objective {
                return Ok(step_size);
            }

            step_size *= 0.5;
        }

        Ok(0.0)
    }

    /// Line search for multi-source inversion.
    ///
    /// ## Algorithm
    ///
    /// First tries `c − α·g` (standard gradient descent, `g = +∂J/∂c`).  If all
    /// halvings fail, tries `c + α·g` as a fallback.  Returns a **signed** step:
    /// positive `α` → caller applies `c − α·g`; negative `α` → caller applies
    /// `c + |α|·g`.  Returns `0.0` when neither direction satisfies sufficient
    /// decrease.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn line_search_multi(
        &self,
        model: &Array3<f64>,
        gradient: &Array3<f64>,
        shots: &[(FwiGeometry, Array2<f64>)],
        grid: &Grid,
    ) -> KwaversResult<f64> {
        let max_halvings = 5;
        let current_obj = self.compute_joint_objective(model, shots, grid)?;

        let mut test_model = Array3::<f64>::zeros(model.shape());

        let mut step = self.parameters.step_size;
        for _ in 0..max_halvings {
            write_trial_model(&mut test_model, model, gradient, -step);
            let test_obj = self.compute_joint_objective(&test_model, shots, grid)?;
            if test_obj < current_obj {
                return Ok(step);
            }
            step *= 0.5;
        }

        let mut step = self.parameters.step_size;
        for _ in 0..max_halvings {
            write_trial_model(&mut test_model, model, gradient, step);
            let test_obj = self.compute_joint_objective(&test_model, shots, grid)?;
            if test_obj < current_obj {
                log::info!(
                    "FWI line search: gradient sign flipped — using c += step · g \
                     (g = −∂J/∂c convention)"
                );
                return Ok(-step);
            }
            step *= 0.5;
        }

        Ok(0.0)
    }
}

#[cfg(test)]
#[path = "search_tests.rs"]
mod tests;
