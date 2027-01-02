//! Large unregularized photoacoustic least-squares solves on Athena.
//!
//! The legacy 1% truncated SVD is preserved only within an explicit small
//! dense-work budget. LSQR starts at zero and solves the untruncated
//! least-squares problem; early stopping is not the same as a hard spectral
//! cutoff. We refuse a nonconverged sparse solve rather than silently return
//! a capped image with a misleading successful result.

use athena_core::{AbsoluteTolerance, ConvergencePolicy, Lsqr, LsqrWorkspace, RelativeTolerance};
use athena_leto::{LetoBackend, RectangularCsrOperator};
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use leto::Array1;

use super::super::time_of_flight::SparseTof;
use super::PhotoacousticLinearSolver;

// Bound both decomposition rank and coefficient allocation (32 MiB f64
// matrix, plus bounded thin-SVD factors and workspace). The rank bound also
// limits decomposition work on a square matrix that would otherwise fit.
const DIRECT_SVD_MAX_ELEMENTS: usize = 4 * 1024 * 1024;
const DIRECT_SVD_MAX_RANK: usize = 256;

fn permits_direct_svd(rows: usize, columns: usize) -> bool {
    rows.min(columns) <= DIRECT_SVD_MAX_RANK
        && rows
            .checked_mul(columns)
            .is_some_and(|elements| elements <= DIRECT_SVD_MAX_ELEMENTS)
}

impl PhotoacousticLinearSolver {
    pub(crate) fn solve_unregularized(
        &self,
        a: SparseTof,
        b: &Array1<f64>,
    ) -> KwaversResult<Array1<f64>> {
        let [m, n] = a.shape();
        if b.len() != m || b.iter().any(|value| !value.is_finite()) {
            return Err(KwaversError::InvalidInput(
                "PA least-squares RHS must be finite and match the operator rows".into(),
            ));
        }
        if permits_direct_svd(m, n) {
            Self::solve_truncated_svd(&a.to_dense(), b.view(), 0.01)
        } else {
            self.solve_sparse_lsqr(a, b)
        }
    }

    fn solve_sparse_lsqr(&self, a: SparseTof, b: &Array1<f64>) -> KwaversResult<Array1<f64>> {
        let [m, n] = a.shape();
        // Transfer the only CSR storage to the provider (no cloned matrix or
        // explicit transpose). Normalize the tiny physical projector scale
        // out of both A and b to prevent the absolute normal-equations test
        // from spuriously accepting the zero solution solely due to SI units.
        let mut csr = a.into_csr();
        let scale = csr
            .values()
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        if scale == 0.0 {
            return Ok(Array1::zeros(n));
        }
        let invalid_scale =
            || KwaversError::InvalidInput("PA sparse LSQR normalization is unrepresentable".into());
        if !scale.is_finite() {
            return Err(invalid_scale());
        }
        for value in csr.values_mut() {
            let normalized = *value / scale;
            if !normalized.is_finite() || (*value != 0.0 && normalized == 0.0) {
                return Err(invalid_scale());
            }
            *value = normalized;
        }
        let rhs = Array1::from_shape_fn([m], |[i]| b[i] / scale);
        if rhs.iter().zip(b.iter()).any(|(&normalized, &original)| {
            !normalized.is_finite() || (original != 0.0 && normalized == 0.0)
        }) {
            return Err(invalid_scale());
        }
        let backend = LetoBackend::<f64>::default();
        let operator = RectangularCsrOperator::new(csr);
        let policy = ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(0.0),
            RelativeTolerance::from_ratio(self.tolerance),
            self.max_iterations,
        )
        .map_err(|error| {
            NumericalError::InvalidOperation(format!("PA sparse LSQR convergence policy: {error}"))
        })?;
        let mut x = Array1::zeros(n);
        let mut workspace = LsqrWorkspace::new(&backend, m, n)
            .map_err(|error| crate::krylov::backend_failure("PA sparse LSQR workspace", &error))?;
        let report = Lsqr::<LetoBackend<f64>>::solve_damped_into(
            &backend,
            &operator,
            &rhs,
            &mut x,
            &mut workspace,
            policy,
            0.0,
        )
        .map_err(|error| NumericalError::SolverFailed {
            method: "PA sparse LSQR".to_owned(),
            reason: error.to_string(),
        })?;
        if !report.converged() {
            return Err(crate::krylov::convergence_failure(
                "PA sparse LSQR",
                &report,
            ));
        }
        if x.iter().any(|value| !value.is_finite()) {
            return Err(NumericalError::Overflow.into());
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::time_of_flight::TimeOfFlight;
    use super::*;
    use kwavers_grid::Grid;

    #[test]
    fn direct_svd_is_bounded_by_rank_and_elements() {
        assert!(permits_direct_svd(128, 1024));
        assert!(!permits_direct_svd(257, 257));
        assert!(!permits_direct_svd(2, DIRECT_SVD_MAX_ELEMENTS));
        assert!(!permits_direct_svd(usize::MAX, 2));
    }

    #[test]
    fn sparse_lsqr_is_scale_invariant_and_handles_inconsistent_data() {
        // Two independent columns with single arrivals at t=1 and 2.
        // Nonzero data at t=3 are outside the operator's range, so the
        // independent least-squares minimizer is [2, 3], not zero.
        let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0).unwrap();
        let sensors = [[-1.0, 0.0, 0.0]];
        let tof = TimeOfFlight {
            grid: &grid,
            sensors: &sensors,
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            n_time: 4,
        };
        for scale in [1.0e-12, 1.0, 1.0e12] {
            let a = tof.assemble(|_| scale).unwrap();
            let b =
                Array1::from_shape_vec([4], vec![0.0, 2.0 * scale, 3.0 * scale, scale]).unwrap();
            let result = PhotoacousticLinearSolver::new()
                .solve_sparse_lsqr(a, &b)
                .unwrap();
            for (&actual, expected) in result.iter().zip([2.0, 3.0]) {
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "scale={scale}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn hard_spectral_cutoff_and_sparse_least_squares_are_distinct() {
        let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0).unwrap();
        let sensors = [[-1.0, 0.0, 0.0]];
        let tof = TimeOfFlight {
            grid: &grid,
            sensors: &sensors,
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            n_time: 4,
        };
        let b = Array1::from_shape_vec([4], vec![0.0, 1.0, 0.005, 0.0]).unwrap();
        let make = || {
            tof.assemble(|r| if r <= 1.0 { 1.0 } else { 0.005 })
                .unwrap()
        };
        let solver = PhotoacousticLinearSolver::new();
        let truncated = solver.solve_unregularized(make(), &b).unwrap();
        let least_squares = solver.solve_sparse_lsqr(make(), &b).unwrap();
        assert!((truncated[0] - 1.0).abs() < 1e-8);
        assert!(truncated[1].abs() < 1e-8);
        for value in least_squares.iter() {
            assert!((*value - 1.0).abs() < 1e-8);
        }
    }

    #[test]
    fn scalable_public_dispatch_uses_sparse_lsqr() {
        let n = DIRECT_SVD_MAX_RANK + 1;
        let grid = Grid::new(n, 1, 1, 1.0, 1.0, 1.0).unwrap();
        let sensors = [[-1.0, 0.0, 0.0]];
        let tof = TimeOfFlight {
            grid: &grid,
            sensors: &sensors,
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            n_time: n + 1,
        };
        let a = tof.assemble(|_| 0.01).unwrap();
        let b = Array1::from_shape_fn([n + 1], |[i]| if i == 0 { 0.0 } else { 0.01 * i as f64 });
        let result = PhotoacousticLinearSolver::new()
            .solve_unregularized(a, &b)
            .unwrap();
        for (i, &actual) in result.iter().enumerate() {
            assert!((actual - (i + 1) as f64).abs() < 1e-8);
        }
    }
}
