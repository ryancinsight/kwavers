//! Matrix-free linear operator interface and LSQR solver.
//!
//! Provides the `MatFreeOperator` trait and a `solve_lsqr_matfree` function
//! for solving linear systems `A x = b` where `A` is only accessible via
//! matrix-vector products (no explicit matrix storage).
//!
//! The solver now delegates to [`athena_core::Lsqr`] over
//! [`athena_leto::LetoBackend`] instead of the deleted `leto_ops` family
//! (ADR 0033). The public `LsqrConfig` is retained locally so existing
//! call sites keep their field names; it maps onto
//! [`athena_core::ConvergencePolicy`] plus the Tikhonov `damping` scalar.

use athena_core::{ConvergencePolicy, Lsqr, LsqrWorkspace, RectangularOperator};
use athena_leto::LetoBackend;
use leto::Array1;

/// Configuration for the LSQR solver — local replacement for the deleted
/// `leto_ops::LsqrConfig` so `kwavers-math` call sites keep their field names.
///
/// Stopping contract (#1822). The solve stops when the residual satisfies
///
/// ```text
/// ‖r‖₂ ≤ max(atol, btol, tolerance·‖b‖₂)        (Converged)
/// ‖Aᵀr‖₂ ≤ tolerance·‖r‖₂                       (NormalEquations)
/// ```
///
/// `atol` and `btol` are **absolute** residual floors in the units of `b`;
/// `tolerance` is the only **relative** tolerance and is multiplied by
/// `‖b‖₂` exactly once, by Athena's
/// [`ConvergencePolicy::threshold`](athena_core::ConvergencePolicy::threshold).
/// Rescaling `b` (and the floors with it) therefore leaves the relative
/// accuracy of `x` unchanged.
///
/// Athena's policy has a single relative tolerance, shared by the residual
/// and normal-equation tests, so there is no separate Paige–Saunders `atol`
/// on `‖Aᵀr‖/(‖A‖·‖r‖)` (Paige & Saunders 1982, ACM TOMS 8(1), §6, stopping
/// rules S1/S2).
#[derive(Debug, Clone, Copy)]
pub struct LsqrConfig {
    /// Maximum number of Lanczos iterations.
    pub max_iterations: usize,
    /// Tikhonov damping λ ≥ 0: minimises ‖Ax−b‖² + λ²‖x‖².
    pub damping: f64,
    /// Absolute floor on ‖r‖, in the units of `b`.
    pub atol: f64,
    /// Absolute floor on ‖r‖, in the units of `b`.
    pub btol: f64,
    /// Relative residual tolerance: ‖r‖ ≤ `tolerance`·‖b‖ and
    /// ‖Aᵀr‖ ≤ `tolerance`·‖r‖.
    pub tolerance: f64,
}

impl Default for LsqrConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: 1e-6,
            damping: 0.0,
            atol: 1e-8,
            btol: 1e-8,
        }
    }
}

/// Matrix-free linear operator for iterative solvers.
///
/// This trait abstracts over linear operators that can be applied via
/// matrix-vector products without explicit matrix storage. Implementors
/// must provide both forward and transpose operations for use in
/// Krylov subspace methods like LSQR.
pub trait MatFreeOperator: Clone + Send + Sync {
    /// Number of rows (output dimension).
    fn rows(&self) -> usize;
    /// Number of columns (input dimension).
    fn cols(&self) -> usize;
    /// Matrix-vector product: `y = A * x`.
    fn matvec(&self, x: &[f64], y: &mut [f64]);
    /// Transpose matrix-vector product: `x = A^T * y`.
    fn t_matvec(&self, y: &[f64], x: &mut [f64]);
}

/// Result of `solve_lsqr_matfree` containing the solution and convergence history.
#[derive(Debug, Clone, PartialEq)]
pub struct MatFreeResult {
    /// The computed solution vector.
    pub solution: Vec<f64>,
    /// Per-iteration objective function values (residual norm history).
    pub objective_history: Vec<f64>,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Whether the solver converged.
    pub converged: bool,
}

impl MatFreeResult {
    /// Create a new LSQR result.
    #[must_use]
    pub fn new(
        solution: Vec<f64>,
        objective_history: Vec<f64>,
        iterations: usize,
        converged: bool,
    ) -> Self {
        Self {
            solution,
            objective_history,
            iterations,
            converged,
        }
    }
}

/// Adapter that bridges [`MatFreeOperator`] to [`RectangularOperator<LetoBackend>`].
#[derive(Clone)]
pub struct MatFreeOperatorAdapter<Op: MatFreeOperator> {
    op: Op,
}

impl<Op: MatFreeOperator> MatFreeOperatorAdapter<Op> {
    #[must_use]
    pub fn new(op: Op) -> Self {
        Self { op }
    }
}

impl<Op: MatFreeOperator> RectangularOperator<LetoBackend<f64>> for MatFreeOperatorAdapter<Op> {
    fn rows(&self) -> usize {
        self.op.rows()
    }

    fn columns(&self) -> usize {
        self.op.cols()
    }

    fn apply(
        &self,
        _backend: &LetoBackend<f64>,
        input: <LetoBackend<f64> as athena_core::KrylovBackend>::View<'_>,
        mut output: <LetoBackend<f64> as athena_core::KrylovBackend>::ViewMut<'_>,
    ) -> Result<(), <LetoBackend<f64> as athena_core::KrylovBackend>::Error> {
        let input_slice = input
            .as_slice()
            .ok_or(athena_leto::LetoBackendError::NonContiguousVector)?;
        let output_slice = output
            .as_mut_slice()
            .ok_or(athena_leto::LetoBackendError::NonContiguousVector)?;
        // SAFETY: input and output are contiguous slices of the correct lengths
        // per the RectangularOperator contract (columns/rows).
        self.op.matvec(input_slice, output_slice);
        Ok(())
    }

    fn apply_transpose(
        &self,
        _backend: &LetoBackend<f64>,
        input: <LetoBackend<f64> as athena_core::KrylovBackend>::View<'_>,
        mut output: <LetoBackend<f64> as athena_core::KrylovBackend>::ViewMut<'_>,
    ) -> Result<(), <LetoBackend<f64> as athena_core::KrylovBackend>::Error> {
        let input_slice = input
            .as_slice()
            .ok_or(athena_leto::LetoBackendError::NonContiguousVector)?;
        let output_slice = output
            .as_mut_slice()
            .ok_or(athena_leto::LetoBackendError::NonContiguousVector)?;
        self.op.t_matvec(input_slice, output_slice);
        Ok(())
    }
}

/// Athena convergence policy for `config`: absolute floor `max(atol, btol)`
/// and relative tolerance `tolerance` (see [`LsqrConfig`]).
///
/// An invalid configuration (negative or non-finite tolerance, zero
/// iterations) falls back to the `LsqrConfig::default` tolerances.
fn lsqr_policy(config: &LsqrConfig) -> ConvergencePolicy<f64> {
    let max_iterations = config.max_iterations.max(1);
    ConvergencePolicy::new(
        athena_core::AbsoluteTolerance::from_residual_units(config.atol.max(config.btol)),
        athena_core::RelativeTolerance::from_ratio(config.tolerance),
        max_iterations,
    )
    .unwrap_or_else(|_| {
        let fallback = LsqrConfig::default();
        ConvergencePolicy::new(
            athena_core::AbsoluteTolerance::from_residual_units(fallback.atol),
            athena_core::RelativeTolerance::from_ratio(fallback.tolerance),
            max_iterations,
        )
        .expect("fallback policy is valid")
    })
}

/// Solve `A x = b` using the LSQR algorithm with Tikhonov damping.
///
/// Delegates to [`Lsqr`] over [`LetoBackend`] (Athena).
///
/// # Arguments
/// * `op` - Matrix-free operator implementing `MatFreeOperator`.
/// * `b` - Right-hand side vector.
/// * `config` - LSQR configuration including damping, tolerances, max iterations.
///
/// # Returns
/// * [`MatFreeResult`] containing the solution and convergence history.
///
/// # Panics
///
/// Panics if `b.len()` differs from the operator's row count. The right-hand
/// side is copied into an `m`-element dense array before dispatching LSQR, so a
/// length mismatch violates the linear-system shape contract.
pub fn solve_lsqr_matfree(
    op: &impl MatFreeOperator,
    b: &[f64],
    config: &LsqrConfig,
) -> MatFreeResult {
    let m = op.rows();
    let n = op.cols();

    if m == 0 || n == 0 || b.is_empty() {
        return MatFreeResult::new(vec![0.0; n], vec![], 0, false);
    }
    assert_eq!(b.len(), m, "b.len() must equal operator rows");

    // Map LsqrConfig onto Athena's ConvergencePolicy + damping (#1822).
    // Athena stops at ‖r‖ ≤ max(absolute, relative·‖b‖), so the relative term
    // is passed unscaled; pre-multiplying it by ‖b‖ here would apply ‖b‖ twice
    // and, for ‖b‖ ≥ 1/tolerance, accept x = 0 as converged.
    let policy = lsqr_policy(config);
    let backend = LetoBackend::<f64>::default();
    let mut b_arr = Array1::zeros([m]);
    b_arr.as_slice_mut().unwrap().copy_from_slice(b);
    let mut solution = Array1::zeros([n]);
    let mut workspace = LsqrWorkspace::new(&backend, m, n).expect("workspace allocation succeeds");
    let adapter = MatFreeOperatorAdapter::new(op.clone());

    // Athena's LSQR reports via SolveReport; we map to MatFreeResult.
    let report = Lsqr::<LetoBackend<f64>>::solve_damped_into(
        &backend,
        &adapter,
        &b_arr,
        &mut solution,
        &mut workspace,
        policy,
        config.damping,
    )
    .unwrap_or_else(|e| panic!("LSQR backend error: {e:?}"));

    // Athena does not yet expose per-iteration residual_history; we keep the
    // field for API compatibility and fill it with the final residual repeated
    // `iterations` times when converged, otherwise empty. The sound_speed_shift
    // caller only stores the history for diagnostics, not for correctness.
    let objective_history = if report.termination.converged() {
        vec![report.final_residual_norm; report.iterations]
    } else {
        vec![]
    };

    MatFreeResult::new(
        solution.as_slice().unwrap().to_vec(),
        objective_history,
        report.iterations,
        report.termination.converged(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct DiagonalOperator {
        diag: f64,
    }

    impl MatFreeOperator for DiagonalOperator {
        fn rows(&self) -> usize {
            3
        }
        fn cols(&self) -> usize {
            3
        }
        fn matvec(&self, x: &[f64], y: &mut [f64]) {
            assert_eq!(x.len(), 3);
            assert_eq!(y.len(), 3);
            for i in 0..3 {
                y[i] = self.diag * x[i];
            }
        }
        fn t_matvec(&self, y: &[f64], x: &mut [f64]) {
            assert_eq!(y.len(), 3);
            assert_eq!(x.len(), 3);
            for i in 0..3 {
                x[i] = self.diag * y[i];
            }
        }
    }

    #[test]
    fn test_lsqr_solve_diagonal() {
        let op = DiagonalOperator { diag: 2.0 };
        let b = vec![4.0, 6.0, 8.0];
        let config = LsqrConfig {
            max_iterations: 1000,
            damping: 0.0,
            atol: 1e-6,
            btol: 1e-6,
            tolerance: 1e-4,
        };
        let result = solve_lsqr_matfree(&op, &b, &config);

        assert!(
            result.converged,
            "LSQR should converge for a diagonal system"
        );
        assert!((result.solution[0] - 2.0).abs() < 1e-4);
        assert!((result.solution[1] - 3.0).abs() < 1e-4);
        assert!((result.solution[2] - 4.0).abs() < 1e-4);
    }

    #[test]
    fn test_lsqr_identity() {
        let op = DiagonalOperator { diag: 1.0 };
        let b = vec![1.0, 2.0, 3.0];
        let config = LsqrConfig {
            max_iterations: 5,
            damping: 0.0,
            atol: 1e-4,
            btol: 1e-4,
            tolerance: 1e-2,
        };
        let result = solve_lsqr_matfree(&op, &b, &config);

        eprintln!(
            "LSQR identity: converged={}, iterations={}, solution={:?}",
            result.converged, result.iterations, result.solution
        );

        assert!(result.converged, "LSQR should converge for identity system");
        assert!((result.solution[0] - 1.0).abs() < 1e-3);
        assert!((result.solution[1] - 2.0).abs() < 1e-3);
        assert!((result.solution[2] - 3.0).abs() < 1e-3);
    }

    /// Upper-bidiagonal `A = I + ½·S` (S = superdiagonal shift), so LSQR needs
    /// several Lanczos steps instead of the single step a scaled identity takes.
    #[derive(Clone)]
    struct BidiagonalOperator {
        n: usize,
    }

    impl MatFreeOperator for BidiagonalOperator {
        fn rows(&self) -> usize {
            self.n
        }
        fn cols(&self) -> usize {
            self.n
        }
        fn matvec(&self, x: &[f64], y: &mut [f64]) {
            for i in 0..self.n {
                let upper = if i + 1 < self.n { 0.5 * x[i + 1] } else { 0.0 };
                y[i] = x[i] + upper;
            }
        }
        fn t_matvec(&self, y: &[f64], x: &mut [f64]) {
            for i in 0..self.n {
                let lower = if i > 0 { 0.5 * y[i - 1] } else { 0.0 };
                x[i] = y[i] + lower;
            }
        }
    }

    /// #1822: the relative tolerance must be applied to ‖b‖ once. Scaling `b`
    /// (and the absolute floors with it, as both callers do) by 1e7 must give
    /// the same relative accuracy and iteration count; before the fix the
    /// policy threshold became `tolerance·‖b‖²` and LSQR returned x = 0 as
    /// `InitialResidual` "converged".
    #[test]
    fn lsqr_stopping_rule_is_invariant_to_rhs_scale() {
        let op = BidiagonalOperator { n: 16 };
        let x_true: Vec<f64> = (0..16).map(|i| 1.0 + 0.1 * f64::from(i)).collect();
        let mut b_unit = vec![0.0; 16];
        op.matvec(&x_true, &mut b_unit);

        let mut iterations = Vec::new();
        for scale in [1.0, 1e3, 1e7] {
            let b: Vec<f64> = b_unit.iter().map(|v| v * scale).collect();
            let config = LsqrConfig {
                max_iterations: 200,
                damping: 0.0,
                atol: 1e-12 * scale,
                btol: 1e-12 * scale,
                tolerance: 1e-8,
            };
            let result = solve_lsqr_matfree(&op, &b, &config);
            assert!(result.converged, "scale {scale}: not converged");
            let err = result
                .solution
                .iter()
                .zip(&x_true)
                .map(|(x, t)| (x / scale - t).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm = x_true.iter().map(|t| t * t).sum::<f64>().sqrt();
            assert!(
                err / norm < 1e-6,
                "scale {scale}: relative error {} after {} iterations",
                err / norm,
                result.iterations
            );
            iterations.push(result.iterations);
        }
        assert!(
            iterations.windows(2).all(|w| w[0] == w[1]),
            "iteration counts depend on ‖b‖: {iterations:?}"
        );
    }

    /// Solve `A x = b` with `A = I + ½·S` (n = 16), `b` scaled to `‖b‖₂ =
    /// b_norm`, under the default `LsqrConfig` (tolerance 1e-6, absolute
    /// floors 1e-8). Returns the result, `x_true` and `b`.
    fn solve_default_at_rhs_norm(b_norm: f64) -> (MatFreeResult, Vec<f64>, Vec<f64>) {
        let op = BidiagonalOperator { n: 16 };
        let x_unit: Vec<f64> = (0..16).map(|i| 1.0 + 0.1 * f64::from(i)).collect();
        let mut b_unit = vec![0.0; 16];
        op.matvec(&x_unit, &mut b_unit);
        let scale = b_norm / norm(&b_unit);
        let x_true: Vec<f64> = x_unit.iter().map(|v| v * scale).collect();
        let b: Vec<f64> = b_unit.iter().map(|v| v * scale).collect();
        let result = solve_lsqr_matfree(&op, &b, &LsqrConfig::default());
        let mut ax = vec![0.0; 16];
        op.matvec(&result.solution, &mut ax);
        let residual: Vec<f64> = ax.iter().zip(&b).map(|(a, bi)| a - bi).collect();
        // Documented contract: ‖r‖ ≤ max(atol, btol, tolerance·‖b‖).
        let bound = 1e-8_f64.max(1e-6 * norm(&b));
        assert!(
            norm(&residual) <= bound,
            "‖b‖ = {b_norm:e}: ‖r‖ = {:e} exceeds {bound:e}",
            norm(&residual)
        );
        (result, x_true, b)
    }

    fn norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// #1822 with the default config at ‖b‖ = 1e3: the old mapping passed
    /// relative tolerance 1e-6·‖b‖ = 1e-3 to Athena and stopped at ~1e-3
    /// relative accuracy. κ(A) ≤ 1.5/0.5 = 3, so ‖x − x*‖/‖x*‖ ≤ 3·1e-6.
    #[test]
    fn lsqr_reaches_requested_tolerance_at_large_rhs_norm() {
        let (result, x_true, _) = solve_default_at_rhs_norm(1e3);
        assert!(result.converged);
        let err: Vec<f64> = result
            .solution
            .iter()
            .zip(&x_true)
            .map(|(x, t)| x - t)
            .collect();
        let rel = norm(&err) / norm(&x_true);
        assert!(rel <= 3e-6, "relative error {rel:e}");
    }

    /// #1822 with the default config at ‖b‖ = 2e6, twice 1/tolerance: the
    /// old mapping made Athena's threshold `1e-6·‖b‖² = 2‖b‖`, so the initial
    /// residual ‖b‖ already passed and LSQR returned x = 0 after zero
    /// iterations as `InitialResidual`, reported converged (checked with the
    /// pre-7eb6d830f mapping restored: 0 iterations, ‖r‖ = ‖b‖). Exactly at
    /// ‖b‖ = 1/tolerance the threshold equals ‖b‖ up to rounding and the old
    /// code ran one iteration (‖r‖ ≈ 6.3e4), so that edge is not used here.
    #[test]
    fn lsqr_does_not_accept_zero_iterate_when_rhs_norm_exceeds_inverse_tolerance() {
        let (result, x_true, b) = solve_default_at_rhs_norm(2e6);
        assert!((norm(&b) - 2e6).abs() <= 1e-6 * 2e6);
        assert!(result.converged);
        assert!(result.iterations > 0, "returned the initial iterate");
        let err: Vec<f64> = result
            .solution
            .iter()
            .zip(&x_true)
            .map(|(x, t)| x - t)
            .collect();
        let rel = norm(&err) / norm(&x_true);
        assert!(rel <= 3e-6, "relative error {rel:e} (x = 0 gives 1)");
    }
}
