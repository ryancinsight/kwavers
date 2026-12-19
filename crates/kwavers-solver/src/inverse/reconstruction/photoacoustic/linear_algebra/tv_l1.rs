//! Total Variation (ISTA) and L1/Lasso (FISTA) regularized solvers.

#[cfg(test)]
use leto::Array2;
use leto::{Array1, ArrayView1};

use athena_core::Termination;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::inverse_problems::TvProximal;
#[cfg(test)]
use kwavers_math::inverse_problems::TvProximalSolution;

use super::super::time_of_flight::SparseTof;
use super::{PhotoacousticLinearSolver, PhotoacousticTvReport};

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
    ) -> KwaversResult<(Array1<f64>, PhotoacousticTvReport)> {
        let [m, n] = a.shape();
        self.solve_tv_impl(
            [m, n],
            &b,
            lambda,
            shape,
            || a.nnz() == 0,
            || {
                let packed = Array1::from_shape_fn([m], |[i]| b[i]);
                let mut atb = Array1::zeros(n);
                a.transpose(&packed, &mut atb);

                // For any real A, ‖AᵀA‖₂ ≤ ‖|A|ᵀ|A|‖∞. For the physical
                // nonnegative projector this is exactly the old normal-matrix
                // infinity-norm bound. Obtain it in O(nnz + n) storage/work
                // without materializing the n-by-n matrix.
                let mut curvature = Array1::<f64>::zeros(n);
                for row in 0..m {
                    let row_sum = a.row(row).map(|(_, value)| value.abs()).sum::<f64>();
                    for (column, coefficient) in a.row(row) {
                        curvature[column] += coefficient.abs() * row_sum;
                    }
                }
                if curvature
                    .iter()
                    .chain(atb.iter())
                    .any(|value| !value.is_finite())
                {
                    return Err(KwaversError::InvalidInput(
                        "TV normal equations must be finite".to_owned(),
                    ));
                }
                let lipschitz = curvature.iter().copied().fold(0.0_f64, f64::max);
                let mut projected = Array1::<f64>::zeros(m);
                Ok((
                    atb,
                    lipschitz,
                    move |x: &Array1<f64>, gradient: &mut Array1<f64>| {
                        a.forward(x, &mut projected);
                        a.transpose(&projected, gradient);
                    },
                ))
            },
        )
    }

    /// Dense reference used only by the standalone TV solver regressions,
    /// including signed arbitrary linear systems. Production PA uses the
    /// sparse adapter above.
    #[cfg(test)]
    pub(crate) fn solve_tv_regularized(
        &self,
        a: &Array2<f64>,
        b: ArrayView1<f64>,
        lambda: f64,
        shape: [usize; 3],
    ) -> KwaversResult<(Array1<f64>, PhotoacousticTvReport)> {
        let [m, n] = a.shape();
        self.solve_tv_impl(
            [m, n],
            &b,
            lambda,
            shape,
            || a.iter().all(|&value| value == 0.0),
            || {
                let b = &b;
                // Identity sensing has exactly unit curvature. Recognize it by logical
                // coordinates without materializing the dense identity normal matrix.
                let identity = m == n
                    && (0..n).all(|row| {
                        (0..n).all(|col| a[[row, col]].to_bits() == f64::from(row == col).to_bits())
                    });
                let (ata, atb, lipschitz) = if identity {
                    // A dense dot starts at +0; keep its treatment of a signed zero RHS.
                    (None, Array1::from_shape_fn([n], |[j]| 0.0 + b[j]), 1.0)
                } else {
                    let at = a.transpose([1, 0]).expect("invariant: TV transpose valid");
                    let mut ata = Array2::<f64>::zeros((n, n));
                    leto_ops::matmul(&at, &a.view(), &mut ata.view_mut())
                        .expect("invariant: TV AᵀA conforms");
                    let mut atb = Array1::<f64>::zeros(n);
                    leto_ops::matvec(&at, b, &mut atb.view_mut())
                        .expect("invariant: TV Aᵀb conforms");

                    // H = AᵀA is symmetric: λ_max(H) ≤ ‖H‖∞, also on nonconstant modes.
                    let mut lipschitz = 0.0_f64;
                    for row in 0..n {
                        let sum = (0..n).map(|col| ata[[row, col]].abs()).sum::<f64>();
                        if !sum.is_finite() || !atb[row].is_finite() {
                            return Err(KwaversError::InvalidInput(
                                "TV normal equations must be finite".to_owned(),
                            ));
                        }
                        lipschitz = lipschitz.max(sum);
                    }
                    (Some(ata), atb, lipschitz)
                };
                Ok((
                    atb,
                    lipschitz,
                    move |x: &Array1<f64>, gradient: &mut Array1<f64>| {
                        if let Some(ata) = &ata {
                            leto_ops::matvec(&ata.view(), &x.view(), &mut gradient.view_mut())
                                .expect("invariant: TV AᵀA·x conforms");
                        } else {
                            for (value, &source) in gradient.iter_mut().zip(x.iter()) {
                                *value = 0.0 + source;
                            }
                        }
                    },
                ))
            },
        )
    }

    // The adapters differ only in how they obtain and apply the normal
    // operator. Keep the proximal objective, stopping semantics and bounds in
    // one implementation.
    fn solve_tv_impl<F: FnMut(&Array1<f64>, &mut Array1<f64>)>(
        &self,
        [m, n]: [usize; 2],
        b: &ArrayView1<f64>,
        lambda: f64,
        shape: [usize; 3],
        is_zero: impl FnOnce() -> bool,
        prepare: impl FnOnce() -> KwaversResult<(Array1<f64>, f64, F)>,
    ) -> KwaversResult<(Array1<f64>, PhotoacousticTvReport)> {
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
        let mut report = PhotoacousticTvReport {
            termination: Termination::InitialResidual,
            iterations: 0,
            gradient_mapping_norm_bound: 0.0,
        };
        if n == 0 {
            return Ok((x, report));
        }
        let (atb, lipschitz, mut apply_normal) = prepare()?;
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
        // ‖L(0 − T(0))‖ ≤ ‖Aᵀb‖.
        report.gradient_mapping_norm_bound = atb.iter().copied().fold(0.0_f64, f64::hypot);
        if !report.gradient_mapping_norm_bound.is_finite() {
            return Err(NumericalError::Overflow.into());
        }
        if report.gradient_mapping_norm_bound <= self.tolerance {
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
        let mut dual = Vec::new();
        let mut weighted_variation = 0.0;

        for iteration in 1..=self.max_iterations {
            apply_normal(&x, &mut gradient);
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
            // The latter includes rounding in the gradient step.
            let mapping_bound =
                lipschitz.mul_add(step.error_bound, mapping_norm + gradient_rounding);
            if !mapping_bound.is_finite() {
                return Err(NumericalError::Overflow.into());
            }
            let accuracy_limited = !step.certified && mapping_norm <= lipschitz * step.error_bound;
            x = Array1::from_shape_vec([n], step.image).map_err(|error| {
                KwaversError::InvalidInput(format!("TV proximal image: {error}"))
            })?;
            weighted_variation = step.weighted_variation;
            report.iterations = iteration;
            report.gradient_mapping_norm_bound = mapping_bound;
            if mapping_bound <= self.tolerance {
                report.termination = Termination::Converged;
                break;
            }
            if stalled || accuracy_limited || mapping_norm == 0.0 {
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
mod tests;

#[cfg(test)]
mod sparse_tests {
    use super::super::super::time_of_flight::TimeOfFlight;
    use super::*;
    use kwavers_grid::Grid;

    #[test]
    fn overlapping_arrivals_give_the_independent_tv_minimizer() {
        // Explicit matrix with fractional arrivals from two voxels and one
        // sensor: rows [0,0], [3/4,0], [1/4,3/4], [0,1/4].
        let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0).unwrap();
        let sensors = [[-1.25, 0.0, 0.0]];
        let a = TimeOfFlight {
            grid: &grid,
            sensors: &sensors,
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            n_time: 4,
        }
        .assemble(|_| 1.0)
        .unwrap();
        // A*[1,3], with H = AᵀA having diagonal 5/8, off-diagonal 3/16.
        // The minimizer of ‖Ax-b‖²/2 + λ|x1-x0| has x1 > x0, so it
        // shifts each voxel toward the other by λ/(5/8−3/16).
        let b = Array1::from_shape_vec([4], vec![0.0, 0.75, 2.5, 0.75]).unwrap();
        let lambda = 0.05;
        let delta = lambda / (0.625 - 0.1875);
        let (result, report) = PhotoacousticLinearSolver::new()
            .solve_sparse_tv_regularized(&a, b.view(), lambda, [2, 1, 1])
            .unwrap();
        assert_eq!(report.termination, Termination::Converged, "{report:?}");
        assert!(report.gradient_mapping_norm_bound <= 1e-8);
        for (&actual, expected) in result.iter().zip([1.0 + delta, 3.0 - delta]) {
            assert!((actual - expected).abs() < 1e-6, "{result:?}");
        }
    }
}
