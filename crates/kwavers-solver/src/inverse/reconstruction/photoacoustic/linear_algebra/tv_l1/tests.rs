use super::super::super::time_of_flight::TimeOfFlight;
use super::*;
use kwavers_grid::Grid;
use leto::Array2;

fn identity_tv(input: &[f64], weight: f64, shape: [usize; 3]) -> KwaversResult<Array1<f64>> {
    let n = input.len();
    let identity = Array2::from_shape_fn([n, n], |[row, col]| if row == col { 1.0 } else { 0.0 });
    let b = Array1::from_shape_vec([n], input.to_vec()).unwrap();
    let solver = PhotoacousticLinearSolver {
        max_iterations: 1,
        tolerance: 1e-8,
    };
    // With A = I, one production ISTA step evaluates prox_(weight * TV)(b).
    solver
        .solve_tv_regularized(&identity, b.view(), weight, shape)
        .map(|(image, _)| image)
}

#[test]
fn tv_regularized_solve_shrinks_a_step_on_every_singleton_axis() {
    for (shape, input) in [
        ([2, 2, 1], [0.0, 0.0, 1.0, 1.0]),
        ([2, 1, 2], [0.0, 0.0, 1.0, 1.0]),
        ([1, 2, 2], [0.0, 1.0, 0.0, 1.0]),
    ] {
        // Each identical pair solves 0.5(x² + (y-1)²) + weight |y-x|.
        for (weight, shift) in [(0.2, 0.2), (0.6, 0.5)] {
            let result = identity_tv(&input, weight, shape).unwrap();
            for (&actual, target) in
                result
                    .iter()
                    .zip(input.map(|value| if value == 0.0 { shift } else { 1.0 - shift }))
            {
                assert!(
                    (actual - target).abs() < 1e-6,
                    "{shape:?}: {actual} != {target}"
                );
            }
        }
    }
}

#[test]
fn tv_regularized_solve_reduces_isotropic_volume_objective() {
    let shape = [2, 2, 2];
    let input = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let weight = 0.05;
    let variation = |image: &[f64]| {
        (0..8)
            .map(|idx| {
                // Independently enumerate each voxel's forward differences.
                [4, 2, 1]
                    .into_iter()
                    .filter(|offset| idx & offset == 0)
                    .map(|offset| (image[idx + offset] - image[idx]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .sum::<f64>()
    };

    let result = identity_tv(&input, weight, shape).unwrap();
    let values = result.as_slice().unwrap();
    let tv_before = variation(&input);
    let tv_after = variation(values);
    let fidelity = 0.5
        * values
            .iter()
            .zip(input)
            .map(|(actual, original)| (actual - original).powi(2))
            .sum::<f64>();
    assert!(tv_after < 0.9 * tv_before);
    assert!(fidelity + weight * tv_after < weight * tv_before);
    assert!((values.iter().sum::<f64>() - input.iter().sum::<f64>()).abs() < 1e-10);
}

#[test]
fn tv_regularized_solve_handles_empty_volumes_and_zero_weight() {
    for shape in [[0, 3, 2], [3, 0, 2], [3, 2, 0]] {
        assert!(identity_tv(&[], 0.1, shape).unwrap().is_empty());
        assert!(identity_tv(&[1.0], 0.1, shape).is_err());
    }
    assert!(identity_tv(&[1.0; 3], 0.1, [2, 2, 1]).is_err());
    let input = [1.0, -2.0, 4.0, -8.0];
    let result = identity_tv(&input, 0.0, [2, 2, 1]).unwrap();
    assert_eq!(result.as_slice().unwrap(), input.as_slice());
}

#[test]
fn tv_regularized_solve_handles_a_constant_vector_in_the_model_null_space() {
    let a = Array2::from_shape_vec([1, 2], vec![1.0, -1.0]).unwrap();
    let b = Array1::from_shape_vec([1], vec![1.0]).unwrap();
    let solver = PhotoacousticLinearSolver::new();
    let (result, _) = solver
        .solve_tv_regularized(&a, b.view(), 0.2, [2, 1, 1])
        .unwrap();
    assert!((result[0] - 0.4).abs() < 1e-6);
    assert!((result[1] + 0.4).abs() < 1e-6);

    let a = Array2::zeros([1, 2]);
    let (result, _) = solver
        .solve_tv_regularized(&a, b.view(), 0.2, [2, 1, 1])
        .unwrap();
    assert_eq!(result.as_slice().unwrap(), [0.0, 0.0].as_slice());
}

#[test]
fn tv_reports_the_iteration_limit_for_the_reported_ill_conditioned_system() {
    let a = Array2::from_shape_vec([2, 2], vec![1.0, 0.0, 0.0, 0.01]).unwrap();
    let b = Array1::from_shape_vec([2], vec![1.0, 1.0]).unwrap();
    let (result, report) = PhotoacousticLinearSolver::new()
        .solve_tv_regularized(&a, b.view(), 1e-5, [1, 2, 1])
        .unwrap();
    assert_eq!(report.termination, Termination::MaxIterations);
    assert_eq!(report.iterations, 1000);
    assert!((result[1] - 9.509).abs() < 0.001);
    // The branch x₁ > x₀ gives the independent objective derivative below.
    let gradient = 0.0001 * result[1] - 0.01 + 1e-5;
    assert!(gradient.abs() > 0.009);
    assert!(report.residual.gradient_mapping_bound().unwrap() >= gradient.abs() - 1e-12);
    assert!(
        report.residual.gradient_mapping_bound().unwrap() <= gradient.abs() + 2e-6,
        "{report:?}"
    );
}

#[test]
fn tv_does_not_treat_exact_data_fit_as_optimal_with_regularization() {
    // At this weight, (0, 1) fits the data exactly but has positive TV.
    let a = Array2::from_shape_vec([2, 2], vec![1.0, 0.0, 1.0, 2.0_f64.sqrt()]).unwrap();
    let b = Array1::from_shape_vec([2], vec![0.0, 2.0_f64.sqrt()]).unwrap();
    let (result, report) = PhotoacousticLinearSolver::new()
        .solve_tv_regularized(&a, b.view(), 3.0, [2, 1, 1])
        .unwrap();
    // A constant x minimizes ½[x² + ((1+√2)x−√2)²].
    let gain = 1.0 + 2.0_f64.sqrt();
    let optimal = gain * 2.0_f64.sqrt() / (1.0 + gain * gain);
    assert_eq!(report.termination, Termination::Converged);
    assert!(report.residual.gradient_mapping_bound().unwrap() <= 1e-8);
    for value in result.iter() {
        assert!((value - optimal).abs() < 1e-7);
    }
}

#[test]
fn tv_large_forward_scale_does_not_hide_unfit_data() {
    let scale = 2.0_f64.powi(28);
    let a = Array2::from_shape_vec([2, 2], vec![scale, 0.0, 0.0, scale / 2.0]).unwrap();
    let b = Array1::ones(2);
    for weight in [0.0, 0.2] {
        let (result, _) = PhotoacousticLinearSolver::new()
            .solve_tv_regularized(&a, b.view(), weight, [2, 1, 1])
            .unwrap();
        let predicted = [scale * result[0], scale * 0.5 * result[1]];
        let expected = [1.0 + weight / scale, 1.0 - 2.0 * weight / scale];
        for (actual, expected) in predicted.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-8,
                "{weight}: {actual} versus {expected}"
            );
        }
    }
}

#[test]
fn tv_antisymmetric_data_uses_a_safe_curvature_bound() {
    let a = Array2::from_shape_vec([2, 2], vec![2.0, -1.0, -1.0, 2.0]).unwrap();
    let b = Array1::from_shape_vec([2], vec![1.0, -1.0]).unwrap();
    // Over x = (c, -c), minimizing (3c − 1)² + 2λc gives c = (3 − λ) / 9.
    for (weight, expected) in [(0.0, 1.0 / 3.0), (0.2, 14.0 / 45.0)] {
        let (result, _) = PhotoacousticLinearSolver::new()
            .solve_tv_regularized(&a, b.view(), weight, [2, 1, 1])
            .unwrap();
        for (actual, expected) in result.iter().zip([expected, -expected]) {
            assert!((actual - expected).abs() < 1e-8, "{weight}: {result:?}");
        }
    }
}

#[test]
fn tv_rejects_an_overflowing_normal_matrix() {
    let a = Array2::from_shape_vec([1, 1], vec![2.0_f64.powi(520)]).unwrap();
    let b = Array1::ones(1);
    let result =
        PhotoacousticLinearSolver::new().solve_tv_regularized(&a, b.view(), 0.0, [1, 1, 1]);
    assert!(
        matches!(result, Err(KwaversError::InvalidInput(ref message)) if message == "TV normal equations must be finite"),
        "unrepresentable curvature: {result:?}"
    );
}

#[test]
fn tv_proximal_matches_the_flat_optimum_for_a_long_step() {
    let input: Vec<_> = (0..128).map(|i| f64::from(i >= 64)).collect();
    // At λ=32 the exact solution for a length-128 unit step is 0.5 everywhere.
    let result = identity_tv(&input, 32.0, [128, 1, 1]).unwrap();
    let image = result.as_slice().unwrap();
    let fidelity = 0.5
        * image
            .iter()
            .zip(input)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>();
    let tv: f64 = image.windows(2).map(|pair| (pair[1] - pair[0]).abs()).sum();
    let objective = fidelity + 32.0 * tv;
    assert!((objective - 16.0).abs() < 1e-6, "objective {objective}");
    assert!(image.iter().all(|x| (x - 0.5).abs() < 1e-4));
}

#[test]
fn tv_zero_budget_reports_a_large_finite_initial_residual_as_capped() {
    let a = Array2::from_shape_vec([2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let b = Array1::from_shape_vec([2], vec![3e200, 4e200]).unwrap();
    let solver = PhotoacousticLinearSolver {
        max_iterations: 0,
        tolerance: 1e-8,
    };
    let (image, report) = solver
        .solve_tv_regularized(&a, b.view(), 1.0, [2, 1, 1])
        .unwrap();
    assert_eq!(image.as_slice().unwrap(), &[0.0, 0.0]);
    assert_eq!(report.iterations, 0);
    assert_eq!(report.termination, Termination::MaxIterations);
    assert!(
        (report.residual.gradient_mapping_bound().unwrap() / 5e200 - 1.0).abs() < 1e-15,
        "{report:?}"
    );
}

#[test]
fn tv_reports_a_small_finite_initial_residual_without_rounding_it_to_zero() {
    let a = Array2::from_shape_vec([2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let b = Array1::from_shape_vec([2], vec![3e-200, 4e-200]).unwrap();
    let solver = PhotoacousticLinearSolver {
        max_iterations: 0,
        tolerance: 1e-8,
    };
    let (image, report) = solver
        .solve_tv_regularized(&a, b.view(), 1.0, [2, 1, 1])
        .unwrap();
    assert_eq!(image.as_slice().unwrap(), &[0.0, 0.0]);
    assert_eq!(report.iterations, 0);
    assert_eq!(report.termination, Termination::InitialResidual);
    assert!(
        (report.residual.gradient_mapping_bound().unwrap() / 5e-200 - 1.0).abs() < 1e-15,
        "{report:?}"
    );
}

#[test]
fn tv_noisy_square_returns_a_finite_denoised_estimate() {
    let side = 64;
    let shape = [side, side, 1];
    let mut seed = 0_u64;
    let mut uniform = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let signal: Vec<_> = (0..side * side)
        .map(|i| f64::from((16..48).contains(&(i / side)) && (16..48).contains(&(i % side))))
        .collect();
    let input = Array1::from_shape_fn([signal.len()], |[i]| {
        let noise = (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
        signal[i] + 0.1 * noise
    });
    let n = input.len();
    let identity = Array2::from_shape_fn([n, n], |[row, col]| f64::from(row == col));
    let variation = |image: &Array1<f64>| {
        (0..n)
            .map(|i| {
                let dx = if i / side + 1 < side {
                    image[i + side] - image[i]
                } else {
                    0.0
                };
                let dy = if i % side + 1 < side {
                    image[i + 1] - image[i]
                } else {
                    0.0
                };
                dx.hypot(dy)
            })
            .sum::<f64>()
    };
    let squared_error = |image: &Array1<f64>, reference: &[f64]| {
        image
            .iter()
            .zip(reference)
            .map(|(actual, reference)| (actual - reference).powi(2))
            .sum::<f64>()
    };

    let mut dual = Vec::new();
    let capped = PhotoacousticLinearSolver::tv_proximal(&input, 0.2, shape, &mut dual).unwrap();
    assert!(capped.error_bound.is_finite());
    assert!(!capped.certified);
    assert!(capped.objective < 0.2 * variation(&input));
    assert_eq!(dual.len(), n);
    assert!(dual
        .iter()
        .all(|p| p[0].hypot(p[1]).hypot(p[2]) <= 0.2 * (1.0 + 4.0 * f64::EPSILON)));

    let one_step = PhotoacousticLinearSolver {
        max_iterations: 1,
        ..PhotoacousticLinearSolver::new()
    };
    let (estimate, report) = one_step
        .solve_tv_regularized(&identity, input.view(), 0.2, shape)
        .unwrap();
    let step_norm = estimate.iter().copied().fold(0.0_f64, f64::hypot);
    assert_eq!(report.termination, Termination::MaxIterations);
    assert_eq!(report.iterations, 1);
    assert!(report.residual.gradient_mapping_bound().unwrap() > step_norm);
    assert_eq!(
        report.residual.gradient_mapping_bound().unwrap(),
        step_norm + capped.error_bound
    );

    for weight in [0.1, 0.2] {
        let (estimate, report) = PhotoacousticLinearSolver::new()
            .solve_tv_regularized(&identity, input.view(), weight, shape)
            .unwrap();
        assert_eq!(
            report.termination,
            Termination::Stagnated,
            "{weight}: {report:?}"
        );
        assert!(report.residual.gradient_mapping_bound().unwrap() > 1e-8);
        assert!(estimate.iter().all(|value| value.is_finite()));
        let objective = 0.5 * squared_error(&estimate, input.as_slice().unwrap())
            + weight * variation(&estimate);
        assert!(
            objective < weight * variation(&input),
            "weight {weight}: {objective}"
        );
        assert!(squared_error(&estimate, &signal) < squared_error(&input, &signal));
    }
}

#[test]
fn tv_does_not_certify_large_scale_rounding_as_convergence() {
    let a = Array2::from_shape_vec([2, 2], vec![1.0, 0.0, 0.0, 0.5]).unwrap();
    let b = Array1::from_shape_vec([2], vec![0.0, 1e100]).unwrap();
    for weight in [0.0, 1e-10] {
        let (image, report) = PhotoacousticLinearSolver::new()
            .solve_tv_regularized(&a, b.view(), weight, [2, 1, 1])
            .unwrap();
        // The second-coordinate derivative is nonzero even though subtracting
        // it from the large finite iterate rounds to the original coordinate.
        let residual = (0.25 * image[1] - 5e99 + weight).abs();
        assert!(residual > 1e80, "{image:?}");
        assert!(!report.termination.converged(), "{report:?}");
        assert!(
            report.residual.gradient_mapping_bound().unwrap() >= residual,
            "{report:?}"
        );
    }
}

#[test]
fn identity_and_permuted_identity_share_the_tv_result() {
    let identity =
        Array2::from_shape_vec([3, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let permuted =
        Array2::from_shape_vec([3, 3], vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let direct = Array1::from_shape_vec([3], vec![-0.0, -1.0, 2.0]).unwrap();
    let reordered = Array1::from_shape_vec([3], vec![2.0, -0.0, -1.0]).unwrap();
    let solver = PhotoacousticLinearSolver::new();
    for lambda in [0.0, 0.2] {
        let (fast, fast_report) = solver
            .solve_tv_regularized(&identity, direct.view(), lambda, [3, 1, 1])
            .unwrap();
        let (dense, dense_report) = solver
            .solve_tv_regularized(&permuted, reordered.view(), lambda, [3, 1, 1])
            .unwrap();
        for (&actual, &expected) in fast.iter().zip(dense.iter()) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "lambda={lambda}");
        }
        assert_eq!(fast_report.termination, dense_report.termination);
        assert_eq!(fast_report.iterations, dense_report.iterations);
        // The identity path evaluates its gradient exactly; the general
        // dense path must also bound the summation error of AᵀA·x and Aᵀb
        // (kwavers#1522), so its certificate is larger by that bound only.
        let (fast, dense) = (
            fast_report.residual.gradient_mapping_bound().unwrap(),
            dense_report.residual.gradient_mapping_bound().unwrap(),
        );
        assert!(fast <= dense && dense - fast < 1e-14, "{fast} {dense}");
    }
}

#[test]
fn tv_proximal_reverse_stride_matches_contiguous_logical_order() {
    let samples = [-0.0, 0.75, -0.25, 2.0, -1.0, 0.5];
    let packed = Array1::from_shape_vec([6], samples.to_vec()).unwrap();
    let mut backing = vec![999.0; 11];
    for (i, value) in samples.into_iter().enumerate() {
        backing[10 - 2 * i] = value;
    }
    let reversed = Array1::new(
        leto::Layout::try_new([6], [-2], 10).unwrap(),
        leto::VecStorage::new(backing),
    )
    .unwrap();
    assert!(reversed.as_slice().is_none());
    let (mut expected_dual, mut actual_dual) = (Vec::new(), Vec::new());
    let expected =
        PhotoacousticLinearSolver::tv_proximal(&packed, 0.4, [2, 3, 1], &mut expected_dual)
            .unwrap();
    let actual =
        PhotoacousticLinearSolver::tv_proximal(&reversed, 0.4, [2, 3, 1], &mut actual_dual)
            .unwrap();
    assert_eq!(actual.objective.to_bits(), expected.objective.to_bits());
    assert_eq!(actual.error_bound.to_bits(), expected.error_bound.to_bits());
    assert_eq!(
        actual.image.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected
            .image
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
    );
    assert_eq!(actual_dual, expected_dual);
    assert!(!expected_dual.is_empty());
}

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
    assert!(report.residual.gradient_mapping_bound().unwrap() <= 1e-8);
    for (&actual, expected) in result.iter().zip([1.0 + delta, 3.0 - delta]) {
        assert!((actual - expected).abs() < 1e-6, "{result:?}");
    }
}
