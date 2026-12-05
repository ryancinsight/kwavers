//! Total Variation (ISTA) and L1/Lasso (FISTA) regularized solvers.

use leto::{Array1, Array2, ArrayView1};

use kwavers_core::error::{KwaversError, KwaversResult};

use super::PhotoacousticLinearSolver;

impl PhotoacousticLinearSolver {
    /// Solve using Total Variation regularization.
    ///
    /// min ½‖Ax − b‖² + λ TV(x)
    ///
    /// Uses the Iterative Shrinkage-Thresholding Algorithm (ISTA). The
    /// Lipschitz constant is estimated via power iteration.
    ///
    /// # Errors
    /// Returns `Err` for a mismatched RHS or volume shape, or when `lambda`
    /// is negative or nonfinite.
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
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(KwaversError::InvalidInput(
                "TV regularization weight must be finite and nonnegative".to_owned(),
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

        let lipschitz = Self::power_method(&ata)?;
        if lipschitz == 0.0 {
            // A zero forward model makes the data term independent of x.
            return Ok(x);
        }
        let step_size = 1.0 / lipschitz;

        for _iter in 0..self.max_iterations {
            // gradient = AᵀA·x − Aᵀb
            let mut gradient = Array1::<f64>::zeros(n);
            leto_ops::matvec(&ata.view(), &x.view(), &mut gradient.view_mut())
                .expect("invariant: TV AᵀA·x conforms");
            for j in 0..n {
                gradient[j] -= atb[j];
            }
            // x_grad = x − step·gradient
            let mut x_grad = Array1::<f64>::zeros(n);
            for j in 0..n {
                x_grad[j] = x[j] - step_size * gradient[j];
            }
            let next = Self::tv_proximal(&x_grad, lambda * step_size, shape);
            let update_norm_squared: f64 = next
                .iter()
                .zip(x.iter())
                .map(|(next, previous)| (next - previous).powi(2))
                .sum();
            x = next;
            // A regularized solution can leave a nonzero data residual.
            if update_norm_squared <= self.tolerance.powi(2) {
                break;
            }

            // residual = A·x − b
            let mut residual = Array1::<f64>::zeros(m);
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
        }

        Ok(x)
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
    fn tv_proximal(x: &Array1<f64>, weight: f64, [nx, ny, nz]: [usize; 3]) -> Array1<f64> {
        if weight == 0.0 || x.len() <= 1 {
            return x.clone();
        }

        // The squared norm of the 3-D forward-difference operator is at most
        // 12. Equal primal/dual steps of 1/4 satisfy the stability bound.
        const STEP: f64 = 0.25;
        const PRIMAL_STEP: f64 = STEP / (1.0 + STEP);
        const SWEEPS: usize = 128;
        let stride_x = ny * nz;
        let mut solution = x.clone();
        let mut extrapolated = x.clone();
        let mut dual = vec![[0.0_f64; 3]; x.len()];
        let stop = 1e-8
            * x.iter()
                .map(|value| (value - x[0]).abs())
                .fold(0.0, f64::max);

        for _ in 0..SWEEPS {
            let mut max_update = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let idx = (i * ny + j) * nz + k;
                        let value = extrapolated[idx];
                        let forward = [
                            if i + 1 < nx {
                                extrapolated[idx + stride_x] - value
                            } else {
                                0.0
                            },
                            if j + 1 < ny {
                                extrapolated[idx + nz] - value
                            } else {
                                0.0
                            },
                            if k + 1 < nz {
                                extrapolated[idx + 1] - value
                            } else {
                                0.0
                            },
                        ];
                        let previous = dual[idx];
                        let [px, py, pz] = &mut dual[idx];
                        *px = STEP.mul_add(forward[0], *px);
                        *py = STEP.mul_add(forward[1], *py);
                        *pz = STEP.mul_add(forward[2], *pz);
                        let norm = px.hypot(*py).hypot(*pz);
                        if norm > weight {
                            let scale = weight / norm;
                            *px *= scale;
                            *py *= scale;
                            *pz *= scale;
                        }
                        for (old, new) in previous.into_iter().zip(dual[idx]) {
                            max_update = max_update.max((new - old).abs());
                        }
                    }
                }
            }

            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let idx = (i * ny + j) * nz + k;
                        // Negative adjoint of the forward differences.
                        let incoming = [
                            if i > 0 { dual[idx - stride_x][0] } else { 0.0 },
                            if j > 0 { dual[idx - nz][1] } else { 0.0 },
                            if k > 0 { dual[idx - 1][2] } else { 0.0 },
                        ];
                        let [px, py, pz] = dual[idx];
                        let div = (px - incoming[0]) + (py - incoming[1]) + (pz - incoming[2]);
                        let delta = PRIMAL_STEP * (div + (x[idx] - solution[idx]));
                        solution[idx] += delta;
                        extrapolated[idx] = solution[idx] + delta;
                        max_update = max_update.max(delta.abs());
                    }
                }
            }
            if max_update <= stop {
                break;
            }
        }

        solution
    }
}

#[cfg(test)]
mod tests;
