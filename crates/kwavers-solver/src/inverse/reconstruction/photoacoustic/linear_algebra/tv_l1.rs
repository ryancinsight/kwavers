//! Total Variation (ISTA) and L1/Lasso (FISTA) regularized solvers.

use leto::{Array1, Array2, ArrayView1};

use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};

use athena_core::Termination;

use super::{PhotoacousticLinearSolver, PhotoacousticTvReport};

impl PhotoacousticLinearSolver {
    /// Minimize ½‖Ax − b‖² + λ TV(x) by proximal gradient iteration.
    ///
    /// The returned estimate is usable when the budget is exhausted. The
    /// report checks optimality at that estimate, so a small data residual
    /// or a small step alone cannot declare convergence.
    pub(crate) fn solve_tv_regularized(
        &self,
        a: &Array2<f64>,
        b: ArrayView1<f64>,
        lambda: f64,
        shape: [usize; 3],
    ) -> KwaversResult<(Array1<f64>, PhotoacousticTvReport)> {
        let [m, n] = a.shape();

        if b.shape()[0] != m {
            return Err(NumericalError::MatrixDimension {
                operation: "Total Variation regularized least squares".to_owned(),
                expected: format!("RHS vector length {m} to match matrix rows {m}"),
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
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(KwaversError::InvalidInput(
                "TV regularization weight must be finite and nonnegative".to_owned(),
            ));
        }

        let mut x = Array1::<f64>::zeros(n);
        let mut report = PhotoacousticTvReport {
            termination: Termination::InitialResidual,
            iterations: 0,
            optimality_residual_norm: 0.0,
        };
        if n == 0 {
            return Ok((x, report));
        }

        // At x = 0 the feasible zero TV dual leaves the residual ‖Aᵀb‖.
        let at = a.transpose([1, 0]).expect("invariant: TV transpose valid");
        let mut atb = Array1::<f64>::zeros(n);
        leto_ops::matvec(&at, &b, &mut atb.view_mut()).expect("invariant: TV Aᵀb conforms");
        let mut gradient = atb.mapv(|value| -value);
        report.optimality_residual_norm = tv_optimality_norm(&x, &gradient, &[], lambda, shape)?;
        if report.optimality_residual_norm <= self.tolerance {
            return Ok((x, report));
        }
        report.termination = Termination::MaxIterations;
        if self.max_iterations == 0 {
            return Ok((x, report));
        }

        let mut ata = Array2::<f64>::zeros((n, n));
        leto_ops::matmul(&at, &a.view(), &mut ata.view_mut()).expect("invariant: TV AᵀA conforms");
        let step_size = 1.0 / Self::power_method(&ata)?;
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(NumericalError::Overflow.into());
        }
        let proximal_weight = lambda * step_size;
        if !proximal_weight.is_finite() {
            return Err(NumericalError::Overflow.into());
        }
        if lambda > 0.0 && proximal_weight == 0.0 && n > 1 {
            return Err(NumericalError::Underflow.into());
        }
        let mut x_grad = Array1::<f64>::zeros(n);
        for iteration in 1..=self.max_iterations {
            for j in 0..n {
                x_grad[j] = (-step_size).mul_add(gradient[j], x[j]);
            }
            let (next, mut dual) =
                Self::tv_proximal(&x_grad, proximal_weight, step_size * self.tolerance, shape);
            x = next;
            // The prox solves the scaled regularizer. Recover the dual
            // variable for the original objective and check it at x.
            for value in dual.iter_mut().flatten() {
                *value /= step_size;
            }
            leto_ops::matvec(&ata.view(), &x.view(), &mut gradient.view_mut())
                .expect("invariant: TV AᵀA·x conforms");
            for j in 0..n {
                gradient[j] -= atb[j];
            }

            report.iterations = iteration;
            report.optimality_residual_norm =
                tv_optimality_norm(&x, &gradient, &dual, lambda, shape)?;
            if report.optimality_residual_norm <= self.tolerance {
                report.termination = Termination::Converged;
                break;
            }
        }

        Ok((x, report))
    }

    /// Power method to estimate the largest eigenvalue of a symmetric matrix.
    ///
    /// Runs 100 iterations of `v ← Av / ‖Av‖` and returns `vᵀAv`.
    ///
    /// # Errors
    /// Always returns `Ok`; signature is `KwaversResult` for consistency with
    /// callers that propagate the error chain.
    fn power_method(a: &Array2<f64>) -> KwaversResult<f64> {
        let n = a.shape()[0];
        let mut v = Array1::<f64>::ones(n);
        let norm0 = leto_ops::dot(&v.view(), &v.view())
            .expect("invariant: power-method ‖v₀‖ conforms")
            .sqrt();
        for j in 0..n {
            v[j] /= norm0;
        }

        let mut eigenvalue = 0.0;
        for _ in 0..100 {
            let mut av = Array1::<f64>::zeros(n);
            leto_ops::matvec(&a.view(), &v.view(), &mut av.view_mut())
                .expect("invariant: power-method A·v conforms");
            eigenvalue = leto_ops::dot(&v.view(), &av.view())
                .expect("invariant: power-method vᵀAv conforms");
            let av_norm = leto_ops::dot(&av.view(), &av.view())
                .expect("invariant: power-method ‖Av‖ conforms")
                .sqrt();
            if av_norm == 0.0 {
                // The initial vector may be in the null space. The maximum
                // absolute row sum still bounds the Lipschitz constant.
                return Ok((0..n)
                    .map(|row| (0..n).map(|col| a[[row, col]].abs()).sum::<f64>())
                    .fold(0.0, f64::max));
            }
            for j in 0..n {
                v[j] = av[j] / av_norm;
            }
        }

        Ok(eigenvalue)
    }

    /// Approximate the isotropic ROF proximal map with Chambolle–Pock
    /// iterations. Forward differences vanish at the volume boundary.
    fn tv_proximal(
        x: &Array1<f64>,
        weight: f64,
        proximal_tolerance: f64,
        shape: [usize; 3],
    ) -> (Array1<f64>, Vec<[f64; 3]>) {
        if weight == 0.0 || x.len() <= 1 {
            return (x.clone(), Vec::new());
        }

        // The squared norm of the 3-D forward-difference operator is at most
        // 12. Equal primal/dual steps of 1/4 satisfy the stability bound.
        const STEP: f64 = 0.25;
        const PRIMAL_STEP: f64 = STEP / (1.0 + STEP);
        const SWEEPS: usize = 128;
        let [nx, ny, nz] = shape;
        let mut solution = x.clone();
        let mut extrapolated = x.clone();
        let mut dual = vec![[0.0_f64; 3]; x.len()];
        let relative_stop = 1e-8
            * x.iter()
                .map(|value| (value - x[0]).abs())
                .fold(0.0, f64::max);
        // A primal update is proportional to the proximal stationarity
        // residual. Limit the update norm by the outer tolerance mapped
        // into this scaled subproblem. The sweep budget stays fixed.
        let stop = relative_stop.min(0.5 * PRIMAL_STEP * proximal_tolerance);

        for _ in 0..SWEEPS {
            let mut update_squared = 0.0;
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let idx = (i * ny + j) * nz + k;
                        let forward = tv_forward(&extrapolated, idx, [i, j, k], shape);
                        let previous = dual[idx];
                        dual[idx] = project_tv_dual(
                            core::array::from_fn(|axis| {
                                STEP.mul_add(forward[axis], previous[axis])
                            }),
                            weight,
                        );
                        for (old, new) in previous.into_iter().zip(dual[idx]) {
                            let delta = new - old;
                            update_squared = delta.mul_add(delta, update_squared);
                        }
                    }
                }
            }

            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let idx = (i * ny + j) * nz + k;
                        let div = tv_divergence(&dual, idx, [i, j, k], shape);
                        let delta = PRIMAL_STEP * (div + (x[idx] - solution[idx]));
                        solution[idx] += delta;
                        extrapolated[idx] = solution[idx] + delta;
                        update_squared = delta.mul_add(delta, update_squared);
                    }
                }
            }
            if update_squared <= stop * stop {
                break;
            }
        }

        (solution, dual)
    }
}

fn tv_forward(
    image: &Array1<f64>,
    idx: usize,
    [i, j, k]: [usize; 3],
    [nx, ny, nz]: [usize; 3],
) -> [f64; 3] {
    let value = image[idx];
    [
        if i + 1 < nx {
            image[idx + ny * nz] - value
        } else {
            0.0
        },
        if j + 1 < ny {
            image[idx + nz] - value
        } else {
            0.0
        },
        if k + 1 < nz {
            image[idx + 1] - value
        } else {
            0.0
        },
    ]
}

fn tv_divergence(
    dual: &[[f64; 3]],
    idx: usize,
    [i, j, k]: [usize; 3],
    [_, ny, nz]: [usize; 3],
) -> f64 {
    let incoming = [
        if i > 0 { dual[idx - ny * nz][0] } else { 0.0 },
        if j > 0 { dual[idx - nz][1] } else { 0.0 },
        if k > 0 { dual[idx - 1][2] } else { 0.0 },
    ];
    let [px, py, pz] = dual[idx];
    (px - incoming[0]) + (py - incoming[1]) + (pz - incoming[2])
}

fn project_tv_dual(vector: [f64; 3], radius: f64) -> [f64; 3] {
    let norm = vector[0].hypot(vector[1]).hypot(vector[2]);
    if norm > radius {
        let scale = radius / norm;
        vector.map(|value| value * scale)
    } else {
        vector
    }
}

fn tv_optimality_norm(
    image: &Array1<f64>,
    gradient: &Array1<f64>,
    dual: &[[f64; 3]],
    lambda: f64,
    shape: [usize; 3],
) -> KwaversResult<f64> {
    let squared: f64 = if dual.is_empty() {
        gradient.iter().map(|value| value * value).sum()
    } else {
        let [nx, ny, nz] = shape;
        let mut squared = 0.0;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let idx = (i * ny + j) * nz + k;
                    let voxel = [i, j, k];
                    // Kᵀ = −divergence. The other KKT condition is that
                    // the TV dual is unchanged by a projected ascent step.
                    let stationarity = gradient[idx] - tv_divergence(dual, idx, voxel, shape);
                    squared = stationarity.mul_add(stationarity, squared);
                    let forward = tv_forward(image, idx, voxel, shape);
                    let current = dual[idx];
                    let projected = project_tv_dual(
                        core::array::from_fn(|axis| current[axis] + forward[axis]),
                        lambda,
                    );
                    for (value, projected_value) in current.into_iter().zip(projected) {
                        let delta = value - projected_value;
                        squared = delta.mul_add(delta, squared);
                    }
                }
            }
        }
        squared
    };
    if !squared.is_finite() {
        return Err(NumericalError::Overflow.into());
    }
    Ok(squared.sqrt())
}

#[cfg(test)]
mod tests;
