//! Total Variation (ISTA) and L1/Lasso (FISTA) regularized solvers.

#[cfg(test)]
use leto::Array2;
use leto::{Array1, ArrayView1};

use athena_core::Termination;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};

use super::super::time_of_flight::SparseTof;
use super::{PhotoacousticLinearSolver, PhotoacousticTvReport};

struct TvProximalStep {
    image: Array1<f64>,
    objective: f64,
    weighted_variation: f64,
    /// Upper bound on the distance to the exact prox, sqrt(2 * duality gap).
    error_bound: f64,
}

impl TvProximalStep {
    fn is_gap_certified(&self) -> bool {
        self.error_bound <= (2e-10_f64).sqrt() * self.objective.sqrt()
    }
}

/// Proximal operator of `weight·TV`: `argmin_u ½‖u − x‖² + weight·TV(u)`
/// with isotropic, unit-spaced forward-difference TV over all three axes
/// of the row-major `shape` (Neumann boundary; Chambolle 2004, eq. 2.1),
/// solved by accelerated projection on the dual ROF problem (Beck &
/// Teboulle 2009, IEEE TIP 18(11):2419) to a relative duality gap of
/// 1e-10. `dual` warm-starts successive calls on similar inputs.
///
/// # Errors
/// Returns `Err` if the proximal objective is not finite.
pub(crate) fn tv_proximal(
    x: &Array1<f64>,
    weight: f64,
    shape: [usize; 3],
    dual: &mut Vec<[f64; 3]>,
) -> KwaversResult<Array1<f64>> {
    PhotoacousticLinearSolver::tv_proximal(x, weight, shape, dual).map(|step| step.image)
}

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

            let step = Self::tv_proximal(&x_grad, weight, shape, &mut dual)?;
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
            let accuracy_limited =
                !step.is_gap_certified() && mapping_norm <= lipschitz * step.error_bound;
            x = step.image;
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

    /// Accelerated projected gradient on the dual ROF objective.
    fn tv_proximal(
        x: &Array1<f64>,
        weight: f64,
        shape: [usize; 3],
        dual: &mut Vec<[f64; 3]>,
    ) -> KwaversResult<TvProximalStep> {
        if weight == 0.0 || x.len() <= 1 || x.iter().all(|&value| value == x[0]) {
            dual.clear();
            return Ok(TvProximalStep {
                image: x.clone(),
                objective: 0.0,
                weighted_variation: 0.0,
                error_bound: 0.0,
            });
        }
        let [nx, ny, nz] = shape;
        let stride = [ny * nz, nz, 1];
        // Store both faces in one byte per voxel instead of decoding the
        // same coordinates via division at every primal and dual sweep.
        let mut neighbors = Vec::with_capacity(x.len());
        for i in 0..nx {
            let x_faces = u8::from(i > 0) | (u8::from(i + 1 < nx) << 3);
            for j in 0..ny {
                let xy_faces = x_faces | (u8::from(j > 0) << 1) | (u8::from(j + 1 < ny) << 4);
                for k in 0..nz {
                    neighbors.push(xy_faces | (u8::from(k > 0) << 2) | (u8::from(k + 1 < nz) << 5));
                }
            }
        }
        let adjacent = |index: usize, axis: usize, forward: bool| {
            let bit = axis + if forward { 3 } else { 0 };
            if neighbors[index] & (1 << bit) == 0 {
                None
            } else if forward {
                Some(index + stride[axis])
            } else {
                Some(index - stride[axis])
            }
        };
        // The scratch iterate is contiguous. Bind the input slice once,
        // packing logical order only if the caller supplied a strided array.
        let samples = x.as_slice().map_or_else(
            || std::borrow::Cow::Owned(x.iter().copied().collect::<Vec<_>>()),
            std::borrow::Cow::Borrowed,
        );
        let diff = |u: &[f64], idx: usize| {
            std::array::from_fn(|axis| adjacent(idx, axis, true).map_or(0.0, |j| u[j] - u[idx]))
        };
        let norm = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
        let primal = |u: &mut [f64], p: &[[f64; 3]], measure_error: bool| {
            let mut error = 0.0_f64;
            for (i, value) in u.iter_mut().enumerate() {
                let div = (0..3)
                    .map(|a| p[i][a] - adjacent(i, a, false).map_or(0.0, |j| p[j][a]))
                    .sum::<f64>();
                *value = samples[i] + div;
                if measure_error {
                    error = error.hypot((*value - samples[i]) - div);
                }
            }
            error
        };
        // Accumulate square roots of the gap terms in a norm so a tiny
        // objective cannot underflow before the distance bound is computed.
        let gap_component =
            |slack: f64, length: f64| core::f64::consts::SQRT_2 * slack.sqrt() * length.sqrt();
        let mut baseline = 0.0;
        let mut baseline_error = 0.0_f64;
        for i in 0..x.len() {
            let length = norm(diff(&samples, i));
            baseline += weight * length;
            baseline_error = baseline_error.hypot(gap_component(weight, length));
        }
        if !baseline.is_finite() {
            return Err(KwaversError::InvalidInput(
                "TV proximal objective must be finite".into(),
            ));
        }
        // With zero dual, the input is a feasible primal baseline and its
        // objective is also its gap. Keep a matching image, gap and dual.
        let mut best = TvProximalStep {
            image: Array1::from_shape_vec([samples.len()], samples.to_vec())
                .expect("invariant: TV sample count matches the copied image"),
            objective: baseline,
            weighted_variation: baseline,
            error_bound: baseline_error,
        };

        // ‖D‖² ≤ 4 per non-singleton axis.
        let active_dimensions: f64 = shape.into_iter().map(|size| f64::from(size > 1)).sum();
        let step = 0.25 / active_dimensions;
        let mut u = vec![0.0; x.len()];
        let mut p = std::mem::take(dual);
        p.resize(x.len(), [0.0; 3]);
        let mut q = p.clone();
        let mut t = 1.0_f64;
        let limit = 16_384.min((64_000_000 / x.len()).max(16));
        for iteration in 0..=limit {
            if iteration % 16 == 0 || iteration == limit {
                let mut error_bound = primal(&mut u, &p, true);
                let mut fidelity = 0.0;
                let mut weighted_variation = 0.0;
                for (i, p) in p.iter().enumerate() {
                    let d = diff(&u, i);
                    let length = norm(d);
                    let difference = u[i] - samples[i];
                    fidelity += difference * (0.5 * difference);
                    weighted_variation += weight * length;
                    if length > 0.0 {
                        let support = (0..3).map(|a| p[a] * (d[a] / length)).sum::<f64>();
                        error_bound =
                            error_bound.hypot(gap_component((weight - support).max(0.0), length));
                    }
                }
                let objective = fidelity + weighted_variation;
                if objective.is_finite()
                    && error_bound.is_finite()
                    && (objective < best.objective
                        || (objective == best.objective && error_bound < best.error_bound))
                {
                    for (best, &value) in best.image.iter_mut().zip(u.iter()) {
                        *best = value;
                    }
                    best.objective = objective;
                    best.weighted_variation = weighted_variation;
                    best.error_bound = error_bound;
                    dual.clone_from(&p);
                }
                if best.is_gap_certified() || iteration == limit {
                    break;
                }
            }

            primal(&mut u, &q, false);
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
        }
        Ok(best)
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
