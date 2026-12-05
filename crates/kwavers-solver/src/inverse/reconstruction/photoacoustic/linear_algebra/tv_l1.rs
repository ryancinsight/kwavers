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
        if b.iter().any(|value| !value.is_finite()) || !lambda.is_finite() || lambda < 0.0 {
            return Err(KwaversError::InvalidInput(
                "TV data and weight must be finite, and the weight nonnegative".to_owned(),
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

        // AᵀA (n×n) and Aᵀb (n) via native leto linear algebra.
        let at = a.transpose([1, 0]).expect("invariant: TV transpose valid");
        let mut ata = Array2::<f64>::zeros((n, n));
        leto_ops::matmul(&at, &a.view(), &mut ata.view_mut()).expect("invariant: TV AᵀA conforms");
        let mut atb = Array1::<f64>::zeros(n);
        leto_ops::matvec(&at, &b, &mut atb.view_mut()).expect("invariant: TV Aᵀb conforms");

        // The symmetric Hessian H = AᵀA has λ_max(H) ≤ ‖H‖∞. This bound\n        // also covers modes orthogonal to the constant vector.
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
        if lipschitz == 0.0 {
            return if a.iter().all(|&value| value == 0.0) {
                Ok((x, report))
            } else {
                Err(KwaversError::InvalidInput(
                    "TV curvature underflowed".to_owned(),
                ))
            };
        }
        let weight = lambda / lipschitz;
        if !weight.is_finite() || (lambda > 0.0 && weight == 0.0) {
            return Err(KwaversError::InvalidInput(
                "TV proximal weight is unrepresentable".to_owned(),
            ));
        }

        // At x = 0 the feasible zero TV dual leaves the residual ‖Aᵀb‖.
        let mut gradient = atb.mapv(|value| -value);
        report.optimality_residual_norm = tv_optimality_norm(&x, &gradient, &[], lambda, shape)?;
        if report.optimality_residual_norm <= self.tolerance {
            return Ok((x, report));
        }
        report.termination = Termination::MaxIterations;

        let mut x_grad = Array1::<f64>::zeros(n);
        for iteration in 1..=self.max_iterations {
            for j in 0..n {
                x_grad[j] = x[j] - gradient[j] / lipschitz;
            }
            if x_grad.iter().any(|value| !value.is_finite()) {
                return Err(KwaversError::InvalidInput("nonfinite TV step".into()));
            }
            let (next, mut dual) = Self::tv_proximal(&x_grad, weight, shape)?;
            x = next;
            // Recover the dual variable for the original objective from
            // the feasible dual of the scaled, gap-checked subproblem.
            for value in dual.iter_mut().flatten() {
                *value *= lipschitz;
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

    /// Accelerated projected gradient on the dual ROF objective.
    fn tv_proximal(
        x: &Array1<f64>,
        weight: f64,
        shape: [usize; 3],
    ) -> KwaversResult<(Array1<f64>, Vec<[f64; 3]>)> {
        if weight == 0.0 || x.len() <= 1 || x.iter().all(|&value| value == x[0]) {
            return Ok((x.clone(), Vec::new()));
        }
        let [_, ny, nz] = shape;
        let stride = [ny * nz, nz, 1];
        let adjacent = |index: usize, axis: usize, forward: bool| {
            let coordinate = index / stride[axis] % shape[axis];
            if forward {
                (coordinate + 1 < shape[axis]).then(|| index + stride[axis])
            } else {
                (coordinate > 0).then(|| index - stride[axis])
            }
        };
        let diff = |u: &Array1<f64>, idx: usize| {
            std::array::from_fn(|axis| adjacent(idx, axis, true).map_or(0.0, |j| u[j] - u[idx]))
        };
        let norm = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
        let primal = |u: &mut Array1<f64>, p: &[[f64; 3]]| {
            u.iter_mut()
                .enumerate()
                .map(|(i, value)| {
                    let div = (0..3)
                        .map(|a| p[i][a] - adjacent(i, a, false).map_or(0.0, |j| p[j][a]))
                        .sum::<f64>();
                    *value = x[i] + div;
                    0.5 * ((*value - x[i]) - div).powi(2)
                })
                .sum::<f64>()
        };
        let baseline = weight * (0..x.len()).map(|i| norm(diff(x, i))).sum::<f64>();
        // ‖D‖² ≤ 4 per non-singleton axis.
        let active_dimensions: f64 = shape.into_iter().map(|size| f64::from(size > 1)).sum();
        let step = 0.25 / active_dimensions;
        let mut u = x.clone();
        let mut p = vec![[0.0; 3]; x.len()];
        let mut q = p.clone();
        let mut t = 1.0_f64;
        let limit = 16_384.min((64_000_000 / x.len()).max(16));
        for iteration in 0..limit {
            primal(&mut u, &q);
            let next_t = (1.0 + (1.0 + 4.0 * t * t).sqrt()) * 0.5;
            let momentum = (t - 1.0) / next_t;
            let mut restart = 0.0;
            for i in 0..x.len() {
                let d = diff(&u, i);
                let v = std::array::from_fn(|a| step.mul_add(d[a], q[i][a]));
                let length = norm(v);
                let factor = if length > weight {
                    weight / length
                } else {
                    1.0
                };
                for a in 0..3 {
                    let next = factor * v[a];
                    let delta = next - p[i][a];
                    restart += (q[i][a] - next) * delta;
                    q[i][a] = next + momentum * delta;
                    p[i][a] = next;
                }
            }
            t = next_t;
            if restart > 0.0 {
                q.copy_from_slice(&p);
                t = 1.0;
            }
            if iteration % 16 == 0 || iteration + 1 == limit {
                let mut gap = primal(&mut u, &p);
                let mut objective = 0.0;
                for (i, p) in p.iter().enumerate() {
                    let d = diff(&u, i);
                    let length = norm(d);
                    objective += 0.5 * (u[i] - x[i]).powi(2) + weight * length;
                    if length > 0.0 {
                        let support = (0..3).map(|a| p[a] * (d[a] / length)).sum::<f64>();
                        gap += (weight - support).max(0.0) * length;
                    }
                }
                if objective.is_normal() && objective <= baseline && gap / objective <= 1e-10 {
                    return Ok((u, p));
                }
            }
        }
        Err(KwaversError::InvalidInput(
            "TV proximal gap did not converge".into(),
        ))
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
