//! Native complex BEM solves through Athena. No expanded real coefficient block.

use athena_core_complex::{
    AbsoluteTolerance, Complex64 as AthenaComplex64, ComplexGmresWorkspace, ComplexLinearOperator,
    ComplexWorkspaceError, ConvergencePolicy, RelativeTolerance, SolveError,
};
use athena_leto_complex::BorrowedComplexJacobi;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::{complex_solve, fft::Complex64};
use leto::{Array1, Array2};
use std::{cell::RefCell, fmt};

/// How the dense complex boundary-element system is solved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ComplexSolve {
    /// Gaussian elimination with partial pivoting (Leto direct reference).
    Direct,
    /// Restarted complex GMRES with right Jacobi preconditioning.
    Gmres {
        /// Relative true-residual target ‖b − A x‖ / ‖b‖.
        tolerance: f64,
        /// Maximum total Krylov steps, including a partial final restart.
        max_iterations: usize,
    },
}

const COMPLEX_RESTART: usize = 60;

/// Reusable native complex solve memory.
///
/// A workspace retains Athena's Krylov basis and linear-size Leto adapter
/// buffers across right-hand sides and matrices of the same dimension. It
/// never owns or caches the matrix or its preconditioner: the current matrix
/// supplies both, so mesh, frequency and diagonal changes cannot lead to reuse
/// of stale operator data.
#[derive(Default)]
pub struct ComplexSolveWorkspace {
    prepared: Option<Prepared>,
}

impl fmt::Debug for ComplexSolveWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComplexSolveWorkspace")
            .field("dimension", &self.prepared.as_ref().map(|p| p.dimension))
            .finish_non_exhaustive()
    }
}

struct Prepared {
    dimension: usize,
    krylov: ComplexGmresWorkspace,
    scratch: LegacyMatvecScratch,
    rhs: Vec<AthenaComplex64>,
    solution: Vec<AthenaComplex64>,
    diagonal: Vec<AthenaComplex64>,
}

impl Prepared {
    fn new(dimension: usize) -> Result<Self, ComplexWorkspaceError> {
        Ok(Self {
            dimension,
            krylov: ComplexGmresWorkspace::new(COMPLEX_RESTART.min(dimension), dimension)?,
            scratch: LegacyMatvecScratch {
                input: Array1::from_elem([dimension], Complex64::ZERO),
                output: Array1::from_elem([dimension], Complex64::ZERO),
            },
            rhs: vec![AthenaComplex64::ZERO; dimension],
            solution: vec![AthenaComplex64::ZERO; dimension],
            diagonal: vec![AthenaComplex64::ZERO; dimension],
        })
    }
}

/// Solve a complex BEM system with an ephemeral workspace.
///
/// For repeated solves, prefer [`ComplexSolveWorkspace::solve`].
///
/// # Errors
///
/// Returns a dimension or policy error for invalid inputs, a convergence
/// failure when the true residual misses the requested tolerance, or a Leto
/// elimination error for a singular direct solve.
pub fn solve_complex(
    a: &Array2<Complex64>,
    b: &Array1<Complex64>,
    method: ComplexSolve,
) -> KwaversResult<Array1<Complex64>> {
    ComplexSolveWorkspace::default().solve(a, b, method)
}

impl ComplexSolveWorkspace {
    /// Solve the dense complex non-Hermitian system `A x = b`.
    ///
    /// Athena operates on the right-preconditioned Krylov system
    /// `A D⁻¹ y = b` and returns the physical iterate `x`. The residual is
    /// evaluated against the original, unscaled matrix. The total iteration
    /// budget is passed without rounding to a restart multiple.
    ///
    /// # Errors
    ///
    /// Returns a dimension or policy error for invalid inputs, a convergence
    /// failure when the true residual misses the requested tolerance, or a
    /// Leto elimination error for a singular direct solve.
    pub fn solve(
        &mut self,
        a: &Array2<Complex64>,
        b: &Array1<Complex64>,
        method: ComplexSolve,
    ) -> KwaversResult<Array1<Complex64>> {
        let n = b.len();
        if a.shape() != [n, n] {
            return Err(KwaversError::Numerical(NumericalError::MatrixDimension {
                operation: "BEM complex solve".to_owned(),
                expected: format!("[{n}, {n}]"),
                actual: format!("{:?}", a.shape()),
            }));
        }

        let (tolerance, max_iterations) = match method {
            ComplexSolve::Direct => {
                if b.iter().all(|v| *v == Complex64::ZERO) {
                    return Ok(Array1::from_elem([n], Complex64::ZERO));
                }
                let a = a.to_contiguous();
                let b = b.to_contiguous();
                return Ok(complex_solve(&a, &b)?);
            }
            ComplexSolve::Gmres {
                tolerance,
                max_iterations,
            } => (tolerance, max_iterations),
        };
        let policy = ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(0.0),
            RelativeTolerance::from_ratio(tolerance),
            max_iterations,
        )
        .map_err(|reason| {
            KwaversError::Numerical(NumericalError::InvalidOperation(format!(
                "invalid BEM complex GMRES tolerance {tolerance:.3e} or budget {max_iterations}: {reason}"
            )))
        })?;
        // An empty system, after validating the policy, is solved exactly.
        if n == 0 {
            return Ok(Array1::from_elem([n], Complex64::ZERO));
        }

        let prepared = match &mut self.prepared {
            Some(current) if current.dimension == n => current,
            slot => slot.insert(
                Prepared::new(n)
                    .map_err(|error| backend_failure("BEM complex GMRES allocation", error))?,
            ),
        };
        for (dst, src) in prepared.rhs.iter_mut().zip(b.iter()) {
            *dst = AthenaComplex64::new(src.re, src.im);
        }
        prepared.solution.fill(AthenaComplex64::ZERO);
        for (i, dst) in prepared.diagonal.iter_mut().enumerate() {
            let d = a[[i, i]];
            // A finite diagonal with no usable reciprocal leaves the row
            // unscaled. Nonfinite entries remain visible to Athena as errors.
            *dst = if d.is_finite() && !d.norm().is_normal() {
                AthenaComplex64::new(1.0, 0.0)
            } else {
                AthenaComplex64::new(d.re, d.im)
            };
        }
        let jacobi = BorrowedComplexJacobi::new(&prepared.diagonal)
            .map_err(|error| backend_failure("BEM complex Jacobi", error))?;
        let operator = LegacyDenseOperator {
            a,
            scratch: RefCell::new(&mut prepared.scratch),
        };
        let _ = solve_operator(
            &mut prepared.krylov,
            &operator,
            &jacobi,
            &prepared.rhs,
            &mut prepared.solution,
            policy,
        )?;
        Ok(Array1::from_shape_fn([n], |[i]| {
            let z = prepared.solution[i];
            Complex64::new(z.re, z.im)
        }))
    }
}

/// Run Athena flexible GMRES for any complex BEM operator. The caller owns the
/// workspace, preconditioner and initial guess. A failed true-residual check
/// returns a numerical error, including when the budget ends mid-restart.
///
/// # Errors
/// Returns a numerical error on malformed operands, failed application or nonconvergence.
pub fn solve_operator<O: ComplexLinearOperator, P: athena_core_complex::ComplexPreconditioner>(
    workspace: &mut ComplexGmresWorkspace,
    operator: &O,
    preconditioner: &P,
    rhs: &[AthenaComplex64],
    solution: &mut [AthenaComplex64],
    policy: ConvergencePolicy<f64>,
) -> KwaversResult<athena_core_complex::SolveReport<f64>> {
    let report = workspace
        .solve(operator, preconditioner, rhs, solution, policy)
        .map_err(|error| solve_failure(&error))?;
    if report.converged() {
        Ok(report)
    } else {
        Err(crate::krylov::convergence_failure_parts(
            "BEM complex GMRES",
            report.termination,
            report.iterations,
            report.initial_residual_norm,
            report.final_residual_norm,
        ))
    }
}

/// Transitional storage bridge: Kwavers' arrays still use Leto 0.52 and
/// Eunomia 0.12, while Athena's complex Krylov capability uses Eunomia 0.13.
/// Only input/output vectors cross this type boundary; never the O(n²)
/// coefficients. Leto owns both contiguous and strided complex matvec.
/// Delete this bridge once the broader Kwavers dependency cohort migrates to
/// Athena's Eunomia generation and use Athena's borrowed dense operator.
struct LegacyDenseOperator<'a> {
    a: &'a Array2<Complex64>,
    scratch: RefCell<&'a mut LegacyMatvecScratch>,
}

struct LegacyMatvecScratch {
    input: Array1<Complex64>,
    output: Array1<Complex64>,
}

impl ComplexLinearOperator for LegacyDenseOperator<'_> {
    fn dimension(&self) -> usize {
        self.a.shape()[0]
    }

    fn apply(
        &self,
        input: &[AthenaComplex64],
        output: &mut [AthenaComplex64],
    ) -> Result<(), ComplexWorkspaceError> {
        if input.len() != self.dimension() || output.len() != self.dimension() {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| ComplexWorkspaceError::OperatorFailure)?;
        let LegacyMatvecScratch {
            input: legacy_input,
            output: legacy_output,
        } = &mut **scratch;
        for (dst, src) in legacy_input.iter_mut().zip(input) {
            *dst = Complex64::new(src.re, src.im);
        }
        leto_ops::matvec(
            &self.a.view(),
            &legacy_input.view(),
            &mut legacy_output.view_mut(),
        )
        .map_err(|_| ComplexWorkspaceError::OperatorFailure)?;
        for (dst, src) in output.iter_mut().zip(legacy_output.iter()) {
            *dst = AthenaComplex64::new(src.re, src.im);
        }
        Ok(())
    }
}

fn backend_failure(operation: &str, error: ComplexWorkspaceError) -> KwaversError {
    KwaversError::Numerical(NumericalError::SolverFailed {
        method: operation.to_owned(),
        reason: error.to_string(),
    })
}

fn solve_failure(error: &SolveError<ComplexWorkspaceError>) -> KwaversError {
    match error {
        SolveError::DimensionMismatch {
            context,
            expected,
            actual,
        } => KwaversError::Numerical(NumericalError::MatrixDimension {
            operation: format!("BEM complex GMRES {context}"),
            expected: expected.to_string(),
            actual: actual.to_string(),
        }),
        SolveError::Backend(backend) => backend_failure("BEM complex GMRES", *backend),
        other => KwaversError::Numerical(NumericalError::SolverFailed {
            method: "BEM complex GMRES".to_owned(),
            reason: other.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relres(a: &Array2<Complex64>, b: &Array1<Complex64>, x: &Array1<Complex64>) -> f64 {
        let residual = (0..b.len())
            .map(|i| {
                let ax: Complex64 = (0..b.len()).map(|j| a[[i, j]] * x[j]).sum();
                (b[i] - ax).norm_sqr()
            })
            .sum::<f64>();
        (residual / b.iter().map(|z| z.norm_sqr()).sum::<f64>()).sqrt()
    }

    #[test]
    fn partial_restart_does_not_round_up_the_iteration_budget() {
        // Independent tridiagonal reference (right preconditioned matrix has
        // unit diagonal and -0.48 off-diagonal). At 61 steps its relative
        // residual is 1.20e-8; it converges with the longer budget.
        let n = 160;
        let a = Array2::from_shape_fn([n, n], |[i, j]| {
            let im = if i == j {
                1.0
            } else if i.abs_diff(j) == 1 {
                -0.48
            } else {
                0.0
            };
            Complex64::new(0.0, im)
        });
        let b = Array1::from_elem([n], Complex64::new(1.0, 0.0));
        let mut workspace = ComplexSolveWorkspace::default();
        let err = workspace
            .solve(
                &a,
                &b,
                ComplexSolve::Gmres {
                    tolerance: 1e-10,
                    max_iterations: 61,
                },
            )
            .unwrap_err();
        match err {
            KwaversError::Numerical(NumericalError::ConvergenceFailed {
                iterations,
                error,
                ..
            }) => {
                assert_eq!(iterations, 61);
                assert!((error - 1.200_627e-8).abs() < 2e-10, "{error}");
            }
            other => panic!("expected a budget-exhausted solve, got {other:?}"),
        }
        let x = workspace
            .solve(
                &a,
                &b,
                ComplexSolve::Gmres {
                    tolerance: 1e-10,
                    max_iterations: 120,
                },
            )
            .unwrap();
        assert!(relres(&a, &b, &x) <= 1e-10);
    }

    #[test]
    fn zero_iterations_are_not_silently_promoted_to_one() {
        let a = Array2::from_elem([1, 1], Complex64::new(0.0, 3.0));
        let b = Array1::from_elem([1], Complex64::new(1.0, 2.0));
        let result = solve_complex(
            &a,
            &b,
            ComplexSolve::Gmres {
                tolerance: 1e-10,
                max_iterations: 0,
            },
        );
        assert!(matches!(
            result,
            Err(KwaversError::Numerical(NumericalError::InvalidOperation(_)))
        ));
    }

    #[test]
    fn zero_diagonal_falls_back_to_identity_not_a_singular_preconditioner() {
        let a = Array2::from_vec(
            [2, 2],
            vec![
                Complex64::ZERO,
                Complex64::new(0.5, 1.0),
                Complex64::new(-2.0, 0.25),
                Complex64::ZERO,
            ],
        )
        .unwrap();
        let b = Array1::from_vec(
            [2],
            vec![Complex64::new(1.0, 0.5), Complex64::new(-0.5, 2.0)],
        )
        .unwrap();
        let method = ComplexSolve::Gmres {
            tolerance: 1e-12,
            max_iterations: 2,
        };
        let x = solve_complex(&a, &b, method).unwrap();
        assert!(relres(&a, &b, &x) <= 1e-12);
        let zero = Array1::from_elem([2], Complex64::ZERO);
        let x_zero = solve_complex(&a, &zero, method).unwrap();
        assert!(x_zero.iter().all(|&z| z == Complex64::ZERO));
    }

    #[test]
    fn reusable_workspace_rebuilds_the_preconditioner_and_clears_the_iterate() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ComplexSolveWorkspace>();
        let mut workspace = ComplexSolveWorkspace::default();
        let method = ComplexSolve::Gmres {
            tolerance: 1e-12,
            max_iterations: 3,
        };
        for n in [3, 3, 2, 2] {
            for scale in [0.5, -2.5] {
                let a = Array2::from_shape_fn([n, n], |[i, j]| {
                    if i == j {
                        Complex64::new(scale, 2.0 + i as f64)
                    } else {
                        Complex64::ZERO
                    }
                });
                let b = Array1::from_shape_fn([n], |[i]| Complex64::new(i as f64 + 1.0, scale));
                let x = workspace.solve(&a, &b, method).unwrap();
                assert!(relres(&a, &b, &x) <= 1e-12);
            }
        }
    }

    #[test]
    fn strided_matrix_and_rhs_are_not_transposed_or_copied_incorrectly() {
        // Owned column-major matrix and negatively strided RHS. The
        // independently constructed manufactured solution detects both
        // transpose and conjugation mistakes.
        let z = Complex64::new;
        let a = Array2::new(
            leto::Layout::try_new([3, 3], [1, 3], 0).unwrap(),
            leto::VecStorage::new(vec![
                z(4.0, 2.0),
                z(-0.3, 0.4),
                z(0.1, -0.5),
                z(0.2, -0.6),
                z(3.0, -1.0),
                z(0.7, 0.3),
                z(-0.4, 0.7),
                z(-0.1, -0.2),
                z(5.0, 0.2),
            ]),
        )
        .unwrap();
        let exact = [z(1.0, -2.0), z(0.25, 0.5), z(-3.0, 0.4)];
        let mut physical: Vec<Complex64> = (0..3)
            .map(|i| (0..3).map(|j| a[[i, j]] * exact[j]).sum())
            .collect();
        physical.reverse();
        let b = Array1::new(
            leto::Layout::try_new([3], [-1], 2).unwrap(),
            leto::VecStorage::new(physical),
        )
        .unwrap();
        assert!(a.as_slice().is_none());
        assert!(b.as_slice().is_none());
        let x = solve_complex(
            &a,
            &b,
            ComplexSolve::Gmres {
                tolerance: 1e-12,
                max_iterations: 3,
            },
        )
        .unwrap();
        assert!(relres(&a, &b, &x) <= 1e-12);
        for (got, reference) in x.iter().zip(exact) {
            assert!((*got - reference).norm() < 1e-10);
        }
    }

    #[test]
    fn nonfinite_operator_cannot_report_convergence() {
        let method = ComplexSolve::Gmres {
            tolerance: 1e-10,
            max_iterations: 2,
        };
        let a = Array2::from_elem([1, 1], Complex64::new(f64::NAN, 0.0));
        for b in [
            Array1::from_elem([1], Complex64::new(1.0, 0.0)),
            Array1::from_elem([1], Complex64::ZERO),
        ] {
            assert!(solve_complex(&a, &b, method).is_err());
        }
        // Finite diagonal: a nonfinite off-diagonal is discovered by the
        // true residual operator, including when the initial iterate is zero.
        let a = Array2::from_shape_fn([2, 2], |[i, j]| {
            if i == j {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(f64::NAN, 0.0)
            }
        });
        let zero = Array1::from_elem([2], Complex64::ZERO);
        assert!(solve_complex(&a, &zero, method).is_err());
    }
}
