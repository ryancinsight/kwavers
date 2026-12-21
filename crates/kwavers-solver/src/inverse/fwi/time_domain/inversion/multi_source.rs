//! Multi-source FWI inversion variants: standard and skull-masked brain imaging.

use super::super::{
    field_ops::{add_assign_field, apply_frozen_reference_or_clamp},
    geometry::FwiGeometry,
    search::SearchStart,
    FwiProcessor,
};
use super::{normalized, ObjectivePass};
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;
use leto::{Array2, Array3};

impl FwiProcessor {
    /// Multi-source FWI inversion.
    ///
    /// Joint objective: `Φ(c) = Σᵢ Jᵢ(c) + R(c)` where each `Jᵢ` is the
    /// per-shot misfit and `R` the configured priors. The reduced gradient is
    /// the sum of per-shot adjoint-state gradients plus `∇R`, and the line
    /// search accepts a step only on sufficient decrease of `Φ` itself.
    ///
    /// # References
    /// - Marquet et al. (2013). *Phys. Med. Biol.* 58, 2937.
    /// - Guasch et al. (2020). *npj Digital Medicine* 3, 28.
    /// # Errors
    /// - Returns [`crate::KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn invert_multi_source(
        &self,
        shots: &[(FwiGeometry, Array2<f64>)],
        initial_model: &Array3<f64>,
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        if shots.is_empty() {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "invert_multi_source requires at least one shot".to_owned(),
                },
            ));
        }
        for (geometry, _) in shots {
            geometry.validate(grid, self.parameters.nt)?;
        }

        self.multi_source_descent(shots, initial_model, grid, None)
    }

    /// Multi-source FWI with a frozen (skull) mask for brain tissue imaging.
    ///
    /// Identical to [`Self::invert_multi_source`] except that:
    /// - Voxels where `frozen_mask` is `true` are never updated.
    /// - Brain voxel velocity is clamped to `[c_min, c_max]` after each iteration (inclusive range).
    ///
    /// Reference: Guasch (2020) §Methods "Brain FWI".
    /// # Errors
    /// - Returns [`crate::KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    #[allow(clippy::too_many_arguments)]
    pub fn invert_multi_source_masked(
        &self,
        shots: &[(FwiGeometry, Array2<f64>)],
        initial_model: &Array3<f64>,
        reference_model: &Array3<f64>,
        frozen_mask: &Array3<bool>,
        c_min: f64,
        c_max: f64,
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        if shots.is_empty() {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "invert_multi_source_masked requires at least one shot".to_owned(),
                },
            ));
        }
        for (geometry, _) in shots {
            geometry.validate(grid, self.parameters.nt)?;
        }

        let frozen = FrozenProjection {
            mask: frozen_mask,
            reference: reference_model,
            c_min,
            c_max,
        };
        self.multi_source_descent(shots, initial_model, grid, Some(&frozen))
    }

    /// The steepest-descent loop shared by [`Self::invert_multi_source`]
    /// and [`Self::invert_multi_source_masked`]: summed per-shot gradients,
    /// the priors on the (masked) graph, and a projected Armijo step on
    /// `Φ = Σᵢ Jᵢ + R` with the run's projection (see `search`).
    fn multi_source_descent(
        &self,
        shots: &[(FwiGeometry, Array2<f64>)],
        initial_model: &Array3<f64>,
        grid: &Grid,
        frozen: Option<&FrozenProjection<'_>>,
    ) -> KwaversResult<Array3<f64>> {
        let label = if frozen.is_some() {
            "FWI masked"
        } else {
            "FWI multi-source"
        };
        let project = |model: &mut Array3<f64>| match frozen {
            Some(f) => {
                apply_frozen_reference_or_clamp(model, f.mask, f.reference, f.c_min, f.c_max)
            }
            None => Self::apply_model_constraints(model),
        };
        let mask = frozen.map(|f| f.mask);
        let (nx, ny, nz) = grid.dimensions();
        let mut current_model = initial_model.clone();
        project(&mut current_model);
        let priors = self.priors(
            current_model.shape(),
            1.0,
            mask,
            [grid.dx, grid.dy, grid.dz],
        )?;

        for iteration in 0..self.parameters.max_iterations {
            let mut total_objective = 0.0_f64;
            let mut total_gradient = Array3::<f64>::zeros((nx, ny, nz));
            for (geometry, observed_data) in shots {
                let (obj, grad) =
                    self.compute_shot_gradient(&current_model, geometry, observed_data, grid)?;
                total_objective += obj;
                add_assign_field(&mut total_gradient, &grad);
            }
            let pass = ObjectivePass::assemble(
                total_objective,
                total_gradient,
                &current_model,
                &priors,
                mask,
            );
            let grad_max = pass
                .preconditioned
                .iter()
                .fold(0.0_f64, |a, x| a.max(x.abs()));
            log::info!(
                "{label} iter {iteration} joint_J={total_objective:.6e} Φ={:.6e} \
                 grad_max={grad_max:.6e}",
                pass.objective
            );
            let direction = normalized(pass.preconditioned);
            let start = SearchStart {
                model: &current_model,
                objective: pass.objective,
                gradient: &pass.gradient,
            };
            let Some(accepted) =
                self.line_search_multi(&start, &direction, &priors, shots, grid, &project)?
            else {
                log::info!(
                    "{label} stalled at iter {iteration}: Φ={:.6e}",
                    pass.objective
                );
                break;
            };
            log::info!(
                "{label} iter {iteration} step_size={:.6e} Φ={:.6e}",
                accepted.step,
                accepted.objective
            );
            current_model = accepted.model;

            let c_max = current_model
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let c_min = current_model.iter().copied().fold(f64::INFINITY, f64::min);
            log::info!("{label} iter {iteration} model_range=[{c_min:.1},{c_max:.1}]");
        }

        Ok(current_model)
    }
}

/// The projection of a masked run: frozen voxels at the reference, brain
/// voxels clamped to `[c_min, c_max]`.
struct FrozenProjection<'a> {
    mask: &'a Array3<bool>,
    reference: &'a Array3<f64>,
    c_min: f64,
    c_max: f64,
}
