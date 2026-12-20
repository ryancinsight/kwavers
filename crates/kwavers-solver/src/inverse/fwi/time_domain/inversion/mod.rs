//! FWI inversion drivers: single-source `invert`, multi-source variants, shot-gradient dispatch.

mod multi_source;
mod quasi_newton;
mod shot_gradient;

use super::field_ops::{add_assign_field, divide_field_in_place, zero_masked_field};
use super::priors::Priors;
use super::search::SearchStart;
use super::{geometry::FwiGeometry, FwiEngine, FwiProcessor};
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;
use leto::Array3;

/// One objective-and-gradient pass at a model `m`.
pub(in crate::inverse::fwi::time_domain) struct ObjectivePass {
    /// `Φ(m) = J(m) + R(m)`, the misfit (summed over shots) plus the priors.
    pub objective: f64,
    /// The search gradient `S·∇J + ∇R`: the misfit gradient through the
    /// 3×3 smoother `S`, plus the prior gradient; un-normalized.
    pub preconditioned: Array3<f64>,
    /// `∇Φ = ∇J + ∇R` with the unsmoothed adjoint `∇J` (exact for the
    /// self-adjoint engine): the line search's directional derivative.
    pub gradient: Array3<f64>,
}

impl ObjectivePass {
    /// Assemble the pass from the misfit and its raw adjoint gradient. With
    /// `frozen`, both gradients vanish on frozen voxels, which the update's
    /// projection holds at their reference (the masked drivers).
    pub(in crate::inverse::fwi::time_domain) fn assemble(
        misfit: f64,
        mut gradient: Array3<f64>,
        model: &Array3<f64>,
        priors: &Priors,
        frozen: Option<&Array3<bool>>,
    ) -> Self {
        if let Some(mask) = frozen {
            zero_masked_field(&mut gradient, mask);
        }
        let mut preconditioned = FwiProcessor::smooth_gradient(&gradient);
        if !priors.is_empty() {
            let mut prior = Array3::<f64>::zeros(model.shape());
            priors.add_gradient(&mut prior, model);
            add_assign_field(&mut preconditioned, &prior);
            add_assign_field(&mut gradient, &prior);
        }
        if let Some(mask) = frozen {
            // Re-zero after smoothing: the smoother leaks free-voxel
            // gradient into frozen voxels.
            zero_masked_field(&mut preconditioned, mask);
            zero_masked_field(&mut gradient, mask);
        }
        Self {
            objective: misfit + priors.energy(model),
            preconditioned,
            gradient,
        }
    }
}

/// `direction / ‖direction‖∞`, unchanged when it is zero or not finite.
///
/// The norm is tested against the smallest normal `f64`, not `ε`: the exact
/// self-adjoint engine's gradients are ~1e-18 for unit-amplitude data (its
/// `dt²·ρc²` source scaling), and an `ε` floor left them unnormalized, so a
/// step of `step_size` along them changed nothing and the drivers stalled.
pub(in crate::inverse::fwi::time_domain) fn normalized(mut direction: Array3<f64>) -> Array3<f64> {
    let max = direction
        .iter()
        .copied()
        .fold(0.0_f64, |a, x| a.max(x.abs()));
    if max >= f64::MIN_POSITIVE && max.is_finite() {
        divide_field_in_place(&mut direction, max);
    }
    direction
}

fn clone_array3(field: &leto::Array3<f64>) -> Array3<f64> {
    field.to_contiguous()
}

impl FwiProcessor {
    /// Perform Full Waveform Inversion (single-source).
    ///
    /// Minimizes `Φ = J + R`: the configured data misfit `J(d_syn, d_obs)`
    /// (default L2 least-squares `J = (dt/2) Σ_{r,t} (d_syn − d_obs)²`; see
    /// [`Self::with_misfit`] for
    /// the cycle-skipping-robust envelope / phase / Wasserstein alternatives)
    /// plus the configured priors `R`, by gradient descent with max-norm
    /// normalization and a projected Armijo line search. The objective,
    /// convergence test and line search use the same `Φ`, and the adjoint
    /// source the selected misfit.
    /// # Errors
    /// - Returns [`crate::KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn invert(
        &self,
        observed_data: &leto::Array2<f64>,
        initial_model: &Array3<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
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

        let mut current_model = initial_model.clone();
        Self::apply_model_constraints(&mut current_model);
        let mut prev_objective: Option<f64> = None;
        let max_iterations = self.parameters.max_iterations;

        // Adaptive FDTV schedule state: the scale used for the *current*
        // iteration is derived from the relative model change observed on the
        // *previous* step (causal), normalized by the largest change seen.
        let adaptive = self.parameters.regularization.directional_tv_adaptive
            && self
                .parameters
                .regularization
                .directional_tv_weight
                .is_active();
        let mut dtv_scale = 1.0_f64;
        let mut max_rel_change = 0.0_f64;

        for iteration in 0..max_iterations {
            let (objective, updated_model, step_size) =
                self.descent_update(&current_model, observed_data, geometry, grid, dtv_scale)?;

            if let Some(previous) = prev_objective {
                let relative_change = (previous - objective).abs() / previous.max(f64::EPSILON);
                if relative_change < self.parameters.tolerance {
                    log::info!(
                        "FWI converged after {iteration} iterations with objective: {objective:.6e}"
                    );
                    break;
                }
            }

            if step_size == 0.0 {
                log::info!(
                    "FWI stalled at iter {iteration}: line search returned no descent step \
                     (Φ={objective:.6e})"
                );
                break;
            }

            if adaptive {
                let rel_change = relative_model_change(&current_model, &updated_model);
                max_rel_change = max_rel_change.max(rel_change);
                dtv_scale = super::gradient::adaptive_dtv_scale(
                    rel_change,
                    max_rel_change,
                    super::gradient::DIRECTIONAL_TV_MIN_SCALE,
                );
                log::info!(
                    "FWI iter {iteration}: Φ={objective:.6e} step={step_size:.6e} \
                     fdtv_scale={dtv_scale:.4}"
                );
            } else {
                log::info!("FWI iter {iteration}: Φ={objective:.6e} step={step_size:.6e}");
            }
            current_model = updated_model;
            prev_objective = Some(objective);
        }

        Ok(current_model)
    }

    /// One gradient-descent step shared by every time-domain FWI driver.
    ///
    /// Runs the forward model at `current_model`, evaluates the full
    /// objective `Φ = J + R` (configured misfit plus active priors),
    /// back-propagates the misfit-specific adjoint source to form the
    /// smoothed and regularized search direction, normalizes it by its
    /// max-norm, and takes a projected Armijo step on `Φ` (see `search`).
    /// Returns `(Φ(current_model), updated_model, step_size)`; when the line
    /// search finds no step (`step_size == 0`), `updated_model` equals the
    /// input model.
    ///
    /// This is the single source of truth for the per-iteration update used by
    /// [`Self::invert`], [`Self::invert_multiscale`](super::FwiProcessor), and
    /// [`Self::invert_encoded`](super::FwiProcessor).
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] from the forward/adjoint solve, the
    ///   misfit evaluation, regularization, or the line search.
    pub(in crate::inverse::fwi::time_domain) fn descent_update(
        &self,
        current_model: &Array3<f64>,
        observed_data: &leto::Array2<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
        dtv_scale: f64,
    ) -> KwaversResult<(f64, Array3<f64>, f64)> {
        let priors = self.priors(
            current_model.shape(),
            dtv_scale,
            None,
            [grid.dx, grid.dy, grid.dz],
        )?;
        let pass =
            self.objective_and_gradient(current_model, observed_data, geometry, grid, &priors)?;
        let direction = normalized(pass.preconditioned);
        let start = SearchStart {
            model: current_model,
            objective: pass.objective,
            gradient: &pass.gradient,
        };
        Ok(
            match self.line_search(&start, &direction, &priors, observed_data, geometry, grid)? {
                Some(accepted) => (pass.objective, accepted.model, accepted.step),
                None => (pass.objective, current_model.clone(), 0.0),
            },
        )
    }

    /// Evaluate `Φ = J + R`, the smoothed search gradient and `∇Φ` at
    /// `current_model` (see [`ObjectivePass`]).
    ///
    /// This is the single forward+adjoint+regularization pass shared by the
    /// steepest-descent driver ([`Self::descent_update`]) and the quasi-Newton
    /// driver ([`Self::invert_lbfgs`](super::FwiProcessor::invert_lbfgs)). The
    /// gradients are returned **un-normalized**: L-BFGS requires the true
    /// gradient so the stored curvature pairs `(s, y = Δg)` retain their
    /// physical scaling.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] from the forward/adjoint solve or
    ///   the misfit evaluation.
    pub(in crate::inverse::fwi::time_domain) fn objective_and_gradient(
        &self,
        current_model: &Array3<f64>,
        observed_data: &leto::Array2<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
        priors: &Priors,
    ) -> KwaversResult<ObjectivePass> {
        let (misfit, gradient) =
            self.forward_misfit_raw_gradient(current_model, observed_data, geometry, grid)?;
        Ok(ObjectivePass::assemble(
            misfit,
            gradient,
            current_model,
            priors,
            None,
        ))
    }

    /// Evaluate the misfit objective and the smoothed, regularized reduced
    /// gradient `g = +∂J/∂c` at `current_model`.
    ///
    /// This is the single forward+adjoint+regularization pass shared by the
    /// steepest-descent driver ([`Self::descent_update`]) and the quasi-Newton
    /// driver ([`Self::invert_lbfgs`](super::FwiProcessor::invert_lbfgs)). Unlike
    /// `descent_update`, the gradient is returned **un-normalized**: L-BFGS
    /// requires the true gradient so the stored curvature pairs
    /// `(s, y = Δg)` retain their physical scaling.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] from the forward/adjoint solve, the
    ///   misfit evaluation, or regularization.
    pub(in crate::inverse::fwi::time_domain) fn misfit_and_gradient(
        &self,
        current_model: &Array3<f64>,
        observed_data: &leto::Array2<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
        dtv_scale: f64,
    ) -> KwaversResult<(f64, Array3<f64>)> {
        let (objective, gradient) =
            self.forward_misfit_raw_gradient(current_model, observed_data, geometry, grid)?;
        let smoothed_gradient = Self::smooth_gradient(&gradient);
        let regularized_gradient = self.apply_regularization(
            &smoothed_gradient,
            current_model,
            dtv_scale,
            None,
            [grid.dx, grid.dy, grid.dz],
        )?;
        Ok((objective, regularized_gradient))
    }

    /// Shared forward + misfit + raw (unsmoothed, unregularized) physics gradient
    /// pass used by [`Self::objective_and_gradient`] and
    /// [`Self::compute_shot_gradient`](super::FwiProcessor::compute_shot_gradient).
    ///
    /// For the exact self-adjoint engine **without** a sponge it takes the
    /// memory-efficient reverse-reconstruction path (`O(N)` peak memory: only the
    /// final two forward states are retained, and the forward field is
    /// reconstructed backward in lockstep with the adjoint sweep). The damped
    /// self-adjoint engine and the FDTD/PSTD `Solver` engine both require the full
    /// stored forward history and use it.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] from the forward/adjoint solve or misfit.
    pub(in crate::inverse::fwi::time_domain) fn forward_misfit_raw_gradient(
        &self,
        current_model: &Array3<f64>,
        observed_data: &leto::Array2<f64>,
        geometry: &FwiGeometry,
        grid: &Grid,
    ) -> KwaversResult<(f64, Array3<f64>)> {
        let source_mask = geometry.source.p_mask.as_ref().map(clone_array3);

        // Exact self-adjoint engine, lossless: reconstruct the forward field
        // backward instead of storing the O(nt·N) history.
        if matches!(self.engine, FwiEngine::SecondOrderSelfAdjoint) && self.sa_damping.is_none() {
            let (synthetic_data, p_last, p_second_last) =
                self.forward_model_self_adjoint_tail(current_model, geometry, grid)?;
            let objective = self.compute_misfit_objective(observed_data, &synthetic_data)?;
            let residual = self.compute_adjoint_source(observed_data, &synthetic_data)?;
            let gradient = self.adjoint_gradient_self_adjoint_reconstructed(
                &residual,
                current_model,
                geometry,
                grid,
                super::forward::ReconstructionSeed {
                    p_last: &p_last,
                    p_second_last: &p_second_last,
                },
                source_mask.as_ref(),
            )?;
            return Ok((objective, gradient));
        }

        let (synthetic_data, forward_history) =
            self.forward_model(current_model, geometry, grid)?;
        let objective = self.compute_misfit_objective(observed_data, &synthetic_data)?;
        let residual = self.compute_adjoint_source(observed_data, &synthetic_data)?;
        let gradient = match self.engine {
            FwiEngine::Solver => {
                let adjoint_source = self.build_adjoint_source(&residual, geometry)?;
                self.adjoint_model(
                    &adjoint_source,
                    current_model,
                    grid,
                    &forward_history,
                    source_mask.as_ref(),
                )?
            }
            FwiEngine::SecondOrderSelfAdjoint => self.adjoint_gradient_self_adjoint(
                &residual,
                current_model,
                geometry,
                grid,
                &forward_history,
                source_mask.as_ref(),
            )?,
        };
        Ok((objective, gradient))
    }
}

/// Relative L2 model change `‖m_new − m_old‖₂ / ‖m_old‖₂` between two iterates.
///
/// Drives the adaptive FDTV schedule ([`super::gradient::adaptive_dtv_scale`]).
/// Returns `0.0` when `m_old` has zero norm (degenerate; treated as no change).
fn relative_model_change(old: &Array3<f64>, new: &Array3<f64>) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut old_sq = 0.0_f64;
    for (o, n) in old.iter().zip(new.iter()) {
        let d = *n - *o;
        diff_sq += d * d;
        old_sq += *o * *o;
    }
    if old_sq <= 0.0 {
        return 0.0;
    }
    (diff_sq / old_sq).sqrt()
}
