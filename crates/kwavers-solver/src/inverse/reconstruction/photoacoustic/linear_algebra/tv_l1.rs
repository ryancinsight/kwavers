//! Total Variation (ISTA) and L1/Lasso (FISTA) regularized solvers.

use leto::{Array1, Array2, ArrayView1};

use kwavers_core::error::{KwaversError, KwaversResult};

use super::PhotoacousticLinearSolver;

impl PhotoacousticLinearSolver {
    /// Solve using Total Variation regularization.
    ///
    /// min ½‖Ax − b‖² + λ TV(x)
    ///
    /// Uses ISTA and index-space TV. Without normalization, λ is squared
    /// data units per image unit.
    ///
    /// # Errors
    /// Returns `Err` for mismatched shapes, nonfinite values, negative
    /// regularization, an unrepresentable scale, or an unqualified TV solve.
    pub fn solve_tv_regularized(
        &self,
        a: &Array2<f64>,
        b: ArrayView1<f64>,
        lambda: f64,
        shape: [usize; 3],
    ) -> KwaversResult<Array1<f64>> {
        let [m, n] = a.shape();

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
        if n == 0 {
            return Ok(x);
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
                Ok(x)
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
        let mut gradient = Array1::<f64>::zeros(n);
        let mut x_grad = Array1::<f64>::zeros(n);
        let mut residual = Array1::<f64>::zeros(if lambda == 0.0 { m } else { 0 });

        for _ in 0..self.max_iterations {
            leto_ops::matvec(&ata.view(), &x.view(), &mut gradient.view_mut())
                .expect("invariant: TV AᵀA·x conforms");
            for j in 0..n {
                x_grad[j] = x[j] - (gradient[j] - atb[j]) / lipschitz;
            }
            if x_grad.iter().any(|value| !value.is_finite()) {
                return Err(KwaversError::InvalidInput("nonfinite TV step".into()));
            }
            let next = Self::tv_proximal(&x_grad, weight, shape)?;
            if lambda == 0.0 {
                x = next;
                leto_ops::matvec(&a.view(), &x.view(), &mut residual.view_mut())
                    .expect("invariant: TV A·x conforms");
                for i in 0..m {
                    residual[i] -= b[i];
                }
                if leto_ops::dot(&residual.view(), &residual.view())
                    .expect("invariant: TV residual norm conforms")
                    .sqrt()
                    < self.tolerance
                {
                    break;
                }
            } else {
                let mapping_norm_squared = next
                    .iter()
                    .zip(x.iter())
                    .map(|(next, previous)| (lipschitz * (next - previous)).powi(2))
                    .sum::<f64>();
                x = next;
                if mapping_norm_squared <= self.tolerance.powi(2) {
                    break;
                }
            }
        }

        Ok(x)
    }

    /// Accelerated projected gradient on the dual ROF objective.
    fn tv_proximal(x: &Array1<f64>, weight: f64, shape: [usize; 3]) -> KwaversResult<Array1<f64>> {
        if weight == 0.0 || x.len() <= 1 || x.iter().all(|&value| value == x[0]) {
            return Ok(x.clone());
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
                    return Ok(u);
                }
            }
        }
        Err(KwaversError::InvalidInput(
            "TV proximal gap did not converge".into(),
        ))
    }
}

#[cfg(test)]
mod tests;
