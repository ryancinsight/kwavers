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
            assert!(
                report.residual.gradient_mapping_bound().unwrap() >= exact,
                "{report:?}"
            );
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

/// The rounding bound costs one `|A|ᵀ|A|` product, as much as a gradient,
/// and can decide nothing while the rest of the certificate exceeds the
/// tolerance, so a solve evaluates it at the start and at its stop only:
/// twice, however many iterations run (it was once per iteration), both
/// when the budget and when stagnation ends the solve.
#[test]
fn tv_rounding_bound_is_evaluated_only_where_it_decides() {
    let a = Array2::from_shape_vec([3, 2], vec![1.0, -0.5, 0.25, 1.0, 0.5, 0.5]).unwrap();
    let b = Array1::from_shape_vec([3], vec![1.0, 2.0, -0.5]).unwrap();
    let sparse = SparseTof::from_dense(&a);
    let magnitudes = sparse.magnitudes();
    assert!(matches!(magnitudes, std::borrow::Cow::Owned(_)));
    let reference = data_term::sparse(&sparse, &b.view()).unwrap();
    let (atb, lipschitz) = (reference.atb.clone(), reference.lipschitz);
    let abs_atb = Array1::from_shape_fn([2], |[j]| {
        (0..3).map(|i| a[[i, j]].abs() * b[i].abs()).sum()
    });
    let calls = std::cell::Cell::new(0);
    let mut projected = Array1::zeros(3);
    let mut abs_projected = Array1::zeros(3);
    for max_iterations in [1, 5, 20, 1000] {
        calls.set(0);
        let solver = PhotoacousticLinearSolver {
            max_iterations,
            tolerance: 0.0,
        };
        let data = DataTerm::new(
            [atb.clone(), abs_atb.clone()],
            lipschitz,
            3,
            |x: &Array1<f64>, out: &mut Array1<f64>| {
                sparse.forward(x, &mut projected);
                sparse.transpose(&projected, out);
            },
            |v: &Array1<f64>, out: &mut Array1<f64>| {
                calls.set(calls.get() + 1);
                magnitudes.forward(v, &mut abs_projected);
                magnitudes.transpose(&abs_projected, out);
            },
        );
        let (_, report) = solver
            .solve_tv_impl([3, 2], &b.view(), 1e-3, [2, 1, 1], || false, || Ok(data))
            .unwrap();
        // The budget ends the short solves; stagnation in floating point
        // (after 31 updates here) ends the long one before its budget.
        if max_iterations <= 20 {
            assert_eq!(report.iterations, max_iterations, "{report:?}");
        } else {
            assert_eq!(report.termination, Termination::Stagnated, "{report:?}");
            assert!(report.iterations > 20, "{report:?}");
        }
        assert_eq!(calls.get(), 2, "{report:?}");
        assert!(report.residual.gradient_mapping_bound().unwrap() > 0.0);
    }
}
