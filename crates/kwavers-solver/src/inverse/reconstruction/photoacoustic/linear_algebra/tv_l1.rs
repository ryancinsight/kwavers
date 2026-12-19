//! Total Variation (ISTA) and L1/Lasso (FISTA) regularized solvers.

use leto::{Array1, ArrayView1};

use athena_core::Termination;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::inverse_problems::TvProximal;
#[cfg(test)]
use kwavers_math::inverse_problems::TvProximalSolution;

use super::super::report::{PhotoacousticResidual, PhotoacousticSolveReport};
use super::super::time_of_flight::SparseTof;
use super::PhotoacousticLinearSolver;
use data_term::{DataTerm, VectorMap};

impl PhotoacousticLinearSolver {
    /// Solve the physical sparse spherical-projection system using total variation.
    ///
    /// min ½‖Ax − b‖² + λ TV(x), with the existing index-space TV proximal
    /// operator and convergence certificate. Neither A nor its normal matrix
    /// is densified in this path.
    pub(crate) fn solve_sparse_tv_regularized(
        &self,
        a: &SparseTof,
        b: ArrayView1<f64>,
        lambda: f64,
        shape: [usize; 3],
    ) -> KwaversResult<(Array1<f64>, PhotoacousticSolveReport)> {
        let [m, n] = a.shape();
        self.solve_tv_impl(
            [m, n],
            &b,
            lambda,
            shape,
            || a.nnz() == 0,
            || data_term::sparse(a, &b),
        )
    }

    // The adapters differ only in how they obtain and apply the normal
    // operator. Keep the proximal objective, stopping semantics and bounds in
    // one implementation.
    fn solve_tv_impl<F, G>(
        &self,
        [m, n]: [usize; 2],
        b: &ArrayView1<f64>,
        lambda: f64,
        shape: [usize; 3],
        is_zero: impl FnOnce() -> bool,
        prepare: impl FnOnce() -> KwaversResult<DataTerm<F, G>>,
    ) -> KwaversResult<(Array1<f64>, PhotoacousticSolveReport)>
    where
        F: VectorMap,
        G: VectorMap,
    {
        if b.shape()[0] != m {
            return Err(kwavers_core::error::NumericalError::MatrixDimension {
                operation: "Total Variation regularized least squares".to_owned(),
                expected: format!("RHS vector length {} to match matrix rows {}", m, m),
                actual: format!("RHS vector length {}", b.shape()[0]),
            }
            .into());
        }

        let voxels = if shape.contains(&0) {
            Some(0)
        } else {
            shape.into_iter().try_fold(1_usize, usize::checked_mul)
        };
        if voxels != Some(n) {
            return Err(KwaversError::InvalidInput(format!(
                "TV volume shape {shape:?} does not contain {n} voxels"
            )));
        }
        if b.iter().any(|value| !value.is_finite()) || !lambda.is_finite() || lambda < 0.0 {
            return Err(KwaversError::InvalidInput(
                "TV data and weight must be finite, and the weight nonnegative".to_owned(),
            ));
        }
        let mut x = Array1::<f64>::zeros(n);
        let mut report = PhotoacousticSolveReport {
            termination: Termination::InitialResidual,
            iterations: 0,
            residual: PhotoacousticResidual::GradientMappingBound(0.0),
        };
        if n == 0 {
            return Ok((x, report));
        }
        let mut data = prepare()?;
        let lipschitz = data.lipschitz;
        if lipschitz == 0.0 {
            return if is_zero() {
                Ok((x, report))
            } else {
                Err(KwaversError::InvalidInput(
                    "TV curvature underflowed".to_owned(),
                ))
            };
        }
        // At zero, nonexpansiveness of the prox and prox(0) = 0 give
        // ‖L(0 − T(0))‖ ≤ ‖Aᵀb‖, plus the rounding of the evaluated Aᵀb.
        let initial = data.atb.iter().copied().fold(0.0_f64, f64::hypot);
        if !initial.is_finite() {
            return Err(NumericalError::Overflow.into());
        }
        let initial_bound = initial + data.gradient_error_bound(&x);
        report.residual = PhotoacousticResidual::GradientMappingBound(initial_bound);
        if initial_bound <= self.tolerance {
            return Ok((x, report));
        }
        report.termination = Termination::MaxIterations;
        if self.max_iterations == 0 {
            return Ok((x, report));
        }

        let weight = lambda / lipschitz;
        if !weight.is_finite() || (lambda > 0.0 && weight == 0.0) {
            return Err(KwaversError::InvalidInput(
                "TV proximal weight is unrepresentable".to_owned(),
            ));
        }
        let prox = TvProximal::new(shape)?;
        let mut gradient = Array1::<f64>::zeros(n);
        let mut x_grad = Array1::<f64>::zeros(n);
        // The pre-step image of the last accepted update (empty until the
        // first one) and that update's mapping bound, whose gradient
        // rounding bound was not yet evaluated.
        let mut previous = Array1::<f64>::zeros(0);
        let mut deferred = None;
        let mut dual = Vec::new();
        let mut weighted_variation = 0.0;

        for iteration in 1..=self.max_iterations {
            (data.apply_normal)(&x, &mut gradient);
            let atb = &data.atb;
            for j in 0..n {
                x_grad[j] = x[j] - (gradient[j] - atb[j]) / lipschitz;
            }
            if x_grad.iter().any(|value| !value.is_finite()) {
                return Err(KwaversError::InvalidInput("nonfinite TV step".into()));
            }

            let samples = x_grad.as_slice().map_or_else(
                || std::borrow::Cow::Owned(x_grad.iter().copied().collect()),
                std::borrow::Cow::Borrowed,
            );
            let step = prox.apply(&samples, weight, &mut dual)?;
            let stalled = if weight > 0.0 {
                let previous_objective = weighted_variation
                    + x.iter()
                        .zip(x_grad.iter())
                        .map(|(previous, gradient_step)| {
                            let difference = previous - gradient_step;
                            difference * (0.5 * difference)
                        })
                        .sum::<f64>();
                // Even an inexact step must reduce the quadratic upper model.
                if step.objective > previous_objective {
                    report.termination = Termination::Stagnated;
                    if let Some(mapping_bound) = deferred {
                        report.residual = PhotoacousticResidual::GradientMappingBound(
                            mapping_bound + data.gradient_error_bound(&previous),
                        );
                    }
                    break;
                }
                step.objective == previous_objective
            } else {
                false
            };
            let mapping_norm = step
                .image
                .iter()
                .zip(x.iter())
                .map(|(&next, &previous)| {
                    let difference = next - previous;
                    if difference.is_finite() {
                        lipschitz * difference
                    } else {
                        lipschitz * next - lipschitz * previous
                    }
                })
                .fold(0.0_f64, f64::hypot);
            let gradient_rounding = (0..n)
                .map(|j| lipschitz.mul_add(x_grad[j] - x[j], gradient[j] - atb[j]))
                .fold(0.0_f64, f64::hypot);
            // The exact proximal-gradient update T is nonexpansive. At the
            // returned image u, ‖u − T(u)‖ ≤ ‖x − u‖ + ‖u − T(x)‖.
            // The latter includes rounding in the gradient step and, since
            // the prox is nonexpansive, the evaluated gradient's own error
            // at x (kwavers#1522).
            let mapping_bound =
                lipschitz.mul_add(step.error_bound, mapping_norm + gradient_rounding);
            if !mapping_bound.is_finite() {
                return Err(NumericalError::Overflow.into());
            }
            // Converged up to the gradient's evaluation accuracy, but that
            // accuracy cannot certify the tolerance: iterating cannot help.
            let accuracy_limited = (!step.certified
                && mapping_norm <= lipschitz * step.error_bound)
                || mapping_bound <= self.tolerance;
            let stops = stalled
                || accuracy_limited
                || mapping_norm == 0.0
                || iteration == self.max_iterations;
            // The rounding bound is nonnegative, so it can only decide
            // convergence once the rest of the certificate is within the
            // tolerance; otherwise it is needed only for the final report.
            let certificate = if stops {
                deferred = None;
                mapping_bound + data.gradient_error_bound(&x)
            } else {
                deferred = Some(mapping_bound);
                mapping_bound
            };
            let image = Array1::from_shape_vec([n], step.image).map_err(|error| {
                KwaversError::InvalidInput(format!("TV proximal image: {error}"))
            })?;
            previous = std::mem::replace(&mut x, image);
            weighted_variation = step.weighted_variation;
            report.iterations = iteration;
            report.residual = PhotoacousticResidual::GradientMappingBound(certificate);
            if certificate <= self.tolerance {
                report.termination = Termination::Converged;
                break;
            }
            if stops {
                if iteration < self.max_iterations {
                    report.termination = Termination::Stagnated;
                }
                break;
            }
        }

        Ok((x, report))
    }

    /// The shared, gap-certified `prox_{weight·TV}` of kwavers-math on the
    /// row-major `shape`, packing a strided input to logical order first.
    #[cfg(test)]
    fn tv_proximal(
        x: &Array1<f64>,
        weight: f64,
        shape: [usize; 3],
        dual: &mut Vec<[f64; 3]>,
    ) -> KwaversResult<TvProximalSolution> {
        let samples: Vec<f64> = x.iter().copied().collect();
        TvProximal::new(shape)?.apply(&samples, weight, dual)
    }
}

#[cfg(test)]
mod cancellation_tests;
mod data_term;
#[cfg(test)]
mod dense_reference;
#[cfg(test)]
mod tests;
