//! Cancellation regressions for the TV convergence certificate
//! (kwavers#1522): the solver must not certify a stationary point that only
//! the rounding of `Aᵀb` or `AᵀA·x` produced.

use super::super::super::time_of_flight::SparseTof;
use super::*;
use leto::Array2;

/// kwavers#1522 (reopened): one voxel (TV ≡ 0), A = [1; 1; 1],
/// b = (2⁵⁴, 1, −2⁵⁴), λ = 1e-5. The exact data gradient at zero is
/// Aᵀ(0 − b) = −1 and the least-squares minimizer is 1/3, but a rounded
/// Aᵀb is 0 in this row order and 1 in the permuted order (2⁵⁴, −2⁵⁴, 1).
/// Uncompensated sums cannot resolve the gradient at this scale (their
/// error bound γ_K·|A|ᵀ|b| is ≈ 2⁵⁵·u·K ≫ 1e-8), so neither order may be
/// certified as converged. Both the dense reference and the production
/// sparse path must report this and keep their finite capped image.
#[test]
fn tv_cancellation_is_not_certified_in_either_row_order() {
    let big = 2.0_f64.powi(54);
    let a = Array2::from_shape_vec([3, 1], vec![1.0; 3]).unwrap();
    let solver = PhotoacousticLinearSolver::new();
    for rows in [[big, 1.0, -big], [big, -big, 1.0]] {
        let b = Array1::from_shape_vec([3], rows.to_vec()).unwrap();
        let dense = solver.solve_tv_regularized(&a, b.view(), 1e-5, [1, 1, 1]);
        let sparse = solver.solve_sparse_tv_regularized(
            &SparseTof::from_dense(&a),
            b.view(),
            1e-5,
            [1, 1, 1],
        );
        for (image, report) in [dense.unwrap(), sparse.unwrap()] {
            // Iterating cannot shrink that evaluation error, so the solver
            // stops early rather than spending its whole budget.
            assert_eq!(report.termination, Termination::Stagnated, "{rows:?}");
            assert!(report.iterations < 10, "{rows:?}: {report:?}");
            assert!(image[0].is_finite());
            // True proximal-gradient mapping norm at x is |3x − 1|.
            let exact = (3.0 * image[0] - 1.0).abs();
            assert!(report.fixed_point_residual >= exact, "{report:?}");
        }
    }
}

/// The same cancellation on a two-voxel TV grid: the first voxel sees the
/// cancelling rows and the second a well-scaled one, so the data gradient
/// cannot be certified even though the second coordinate is resolved.
#[test]
fn tv_cancellation_in_one_column_blocks_certification_of_the_volume() {
    let big = 2.0_f64.powi(54);
    let a = Array2::from_shape_vec([4, 2], vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
    let b = Array1::from_shape_vec([4], vec![big, 1.0, -big, 2.0]).unwrap();
    let (image, report) = PhotoacousticLinearSolver::new()
        .solve_sparse_tv_regularized(&SparseTof::from_dense(&a), b.view(), 1e-5, [2, 1, 1])
        .unwrap();
    assert!(!report.termination.converged(), "{report:?}; {image:?}");
    assert!(image.iter().all(|value| value.is_finite()));
}
