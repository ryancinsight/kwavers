use super::config::{SirtAlgorithm, SirtConfig, SirtResult};
use super::reconstructor::SirtReconstructor;
use kwavers_math::inverse_problems::RegularizationConfig;
use leto::{Array1, Array2, Array3};

#[test]
fn test_sirt_config_default() {
    let cfg = SirtConfig::default();
    assert_eq!(cfg.algorithm, SirtAlgorithm::Sirt);
    assert_eq!(cfg.max_iterations, 100);
    assert!(cfg.relaxation_factor > 0.0 && cfg.relaxation_factor <= 1.0);
}

#[test]
fn test_sirt_config_builder() {
    let cfg = SirtConfig::default()
        .with_sirt()
        .with_iterations(50)
        .with_relaxation(0.3);

    assert_eq!(cfg.algorithm, SirtAlgorithm::Sirt);
    assert_eq!(cfg.max_iterations, 50);
    assert!((cfg.relaxation_factor - 0.3).abs() < 1e-10);
}

#[test]
fn test_art_config() {
    let cfg = SirtConfig::default().with_art();
    assert_eq!(cfg.algorithm, SirtAlgorithm::Art);
}

#[test]
fn test_algorithm_display() {
    assert_eq!(format!("{}", SirtAlgorithm::Sirt), "SIRT");
    assert_eq!(format!("{}", SirtAlgorithm::Art), "ART");
}

#[test]
fn test_reconstructor_creation() {
    let cfg = SirtConfig::default();
    let _reconstructor = SirtReconstructor::new(cfg);
}

#[test]
fn test_relaxation_factor_clamping() {
    let cfg1 = SirtConfig::default().with_relaxation(2.0);
    assert!(cfg1.relaxation_factor <= 1.0);

    let cfg2 = SirtConfig::default().with_relaxation(-0.5);
    assert!(cfg2.relaxation_factor >= 0.001);
}

#[test]
fn test_sirt_result_structure() {
    let result = SirtResult {
        image: Array3::zeros((10, 10, 10)),
        iterations: 42,
        final_residual: 0.001,
        residual_history: vec![1.0, 0.9, 0.8, 0.7],
        converged: true,
        computation_time: 1.23,
        tv_worst_certificate: None,
        uncertified_tv_steps: 0,
    };

    assert_eq!(result.iterations, 42);
    assert!(result.converged);
    assert!(result.computation_time > 0.0);
}

fn unregularized_sirt(iterations: usize) -> SirtConfig {
    SirtConfig::default()
        .with_regularization(RegularizationConfig::none())
        .with_iterations(iterations)
}

#[test]
fn sirt_first_update_is_row_and_column_normalized() {
    // Rows [1,2,0] and [3,1,0], data [3,4], relaxation 0.5.
    // Row-normalized residual [1,1]; A^T r = [4,3,0].
    // Column sums [4,3,0] give x=[0.5,0.5,0].
    let a = Array2::from_shape_vec([2, 3], vec![1.0, 2.0, 0.0, 3.0, 1.0, 0.0]).unwrap();
    let b = Array1::from_vec([2], vec![3.0, 4.0]).unwrap();
    let result = SirtReconstructor::new(unregularized_sirt(1))
        .reconstruct(&a, &b, (3, 1, 1))
        .unwrap();
    assert_eq!(result.image[[0, 0, 0]], 0.5);
    assert_eq!(result.image[[1, 0, 0]], 0.5);
    assert_eq!(result.image[[2, 0, 0]], 0.0);
}

#[test]
fn sirt_solution_and_iteration_count_are_scale_invariant() {
    let a = Array2::from_shape_vec([3, 2], vec![1.0, 2.0, 3.0, 1.0, 0.0, 1.0]).unwrap();
    let b = Array1::from_vec([3], vec![5.0, 5.0, 2.0]).unwrap();
    let mut config = unregularized_sirt(500);
    config.tolerance = 1e-9;
    config.min_relative_change = 0.0;
    let solver = SirtReconstructor::new(config);
    let reference = solver.reconstruct(&a, &b, (2, 1, 1)).unwrap();
    assert!(reference.converged);
    assert!((reference.image[[0, 0, 0]] - 1.0).abs() < 1e-8);
    assert!((reference.image[[1, 0, 0]] - 2.0).abs() < 1e-8);
    for scale in [1e-15, 1e-9, 1e-6, 1e-3, 1e3] {
        let scaled_a = a.mapv(|value| value * scale);
        let scaled_b = b.mapv(|value| value * scale);
        let result = solver.reconstruct(&scaled_a, &scaled_b, (2, 1, 1)).unwrap();
        assert!(result.converged, "scale {scale}");
        assert_eq!(result.iterations, reference.iterations);
        for (actual, expected) in result.image.iter().zip(reference.image.iter()) {
            assert!((actual - expected).abs() < 1e-12, "scale {scale}");
        }
    }
}

#[test]
fn sirt_signed_matrix_keeps_signed_forward_and_transpose() {
    let a = Array2::from_shape_vec([2, 2], vec![1.0, -1.0, 1.0, 1.0]).unwrap();
    let b = Array1::from_vec([2], vec![-1.0, 3.0]).unwrap();
    let result = SirtReconstructor::new(unregularized_sirt(500))
        .reconstruct(&a, &b, (2, 1, 1))
        .unwrap();
    assert!(result.converged);
    assert!((result.image[[0, 0, 0]] - 1.0).abs() < 1e-5);
    assert!((result.image[[1, 0, 0]] - 2.0).abs() < 1e-5);
}

#[test]
fn sirt_unobservable_data_does_not_mask_observable_residual() {
    let a = Array2::from_shape_vec([2, 1], vec![1.0, 0.0]).unwrap();
    let b = Array1::from_vec([2], vec![2.0, 1e12]).unwrap();
    let result = SirtReconstructor::new(unregularized_sirt(100))
        .reconstruct(&a, &b, (1, 1, 1))
        .unwrap();
    assert!(result.iterations > 2);
    assert!(result.converged);
    assert!((result.image[[0, 0, 0]] - 2.0).abs() < 1e-5);
    assert_eq!(result.final_residual, 1e12);
}

#[test]
fn sirt_stagnation_is_not_convergence() {
    let a = Array2::from_shape_vec([2, 1], vec![1.0, 1.0]).unwrap();
    let b = Array1::from_vec([2], vec![1.0, -1.0]).unwrap();
    let result = SirtReconstructor::new(unregularized_sirt(100))
        .reconstruct(&a, &b, (1, 1, 1))
        .unwrap();
    assert!(!result.converged);
    assert_eq!(result.iterations, 2);
    assert!((result.final_residual - core::f64::consts::SQRT_2).abs() < 1e-12);
}

#[test]
fn art_replaces_the_old_cyclic_row_sweep_with_its_actual_name() {
    // A = [[1, 0], [1, 1]], b = [2, 5], relaxation = 0.5.
    // First row gives [1, 0], second row adds [1, 1].
    let a = Array2::from_shape_vec([2, 2], vec![1.0, 0.0, 1.0, 1.0]).unwrap();
    let b = Array1::from_vec([2], vec![2.0, 5.0]).unwrap();
    let config = unregularized_sirt(1).with_art();
    let result = SirtReconstructor::new(config)
        .reconstruct(&a, &b, (2, 1, 1))
        .unwrap();
    assert!((result.image[[0, 0, 0]] - 2.0).abs() < 1e-14);
    assert!((result.image[[1, 0, 0]] - 1.0).abs() < 1e-14);
    assert_eq!(result.iterations, 1);
    assert!(!result.converged);
}

pub(super) fn identity_system(n: usize) -> Array2<f64> {
    Array2::from_shape_fn([n, n], |[i, j]| if i == j { 1.0 } else { 0.0 })
}

pub(super) fn regularized_sirt(
    regularization: RegularizationConfig,
    iterations: usize,
) -> SirtConfig {
    let mut config = SirtConfig::default()
        .with_regularization(regularization)
        .with_iterations(iterations);
    config.tolerance = 0.0;
    config.min_relative_change = 0.0;
    config
}

/// With A = I the regularized SIRT fixed point solves
/// `(x − b) + w·x = 0`, i.e. `x = b/(1 + w)` (kwavers#1386: the zero model
/// made Tikhonov a no-op, so the iterate converged to `b`).
#[test]
fn sirt_tikhonov_regularizes_the_iterate() {
    let b = Array1::from_vec([4], vec![1.0, -2.0, 3.0, 0.5]).unwrap();
    let weight = 0.25;
    let config = regularized_sirt(RegularizationConfig::none().with_tikhonov(weight), 200);
    let result = SirtReconstructor::new(config)
        .reconstruct(&identity_system(4), &b, (4, 1, 1))
        .unwrap();
    for (actual, &data) in result.image.iter().zip(b.iter()) {
        assert!(
            (actual - data / (1.0 + weight)).abs() < 1e-12,
            "{actual} vs {data}"
        );
    }
}

fn anisotropic_tv(image: &Array3<f64>) -> f64 {
    let [nx, ny, _] = image.shape();
    let mut total = 0.0;
    for i in 0..nx {
        for j in 0..ny {
            if i + 1 < nx {
                total += (image[[i + 1, j, 0]] - image[[i, j, 0]]).abs();
            }
            if j + 1 < ny {
                total += (image[[i, j + 1, 0]] - image[[i, j, 0]]).abs();
            }
        }
    }
    total
}

/// The 8×8 denoise problem from the #1863 review (A = I): a noisy step image.
fn noisy_step() -> (Array3<f64>, Array1<f64>) {
    let (nx, ny) = (8, 8);
    let truth = Array3::from_shape_fn([nx, ny, 1], |[i, _, _]| if i < nx / 2 { 0.0 } else { 1.0 });
    let noise = |idx: usize| {
        let x = (idx as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
        0.3 * (x - x.floor() - 0.5)
    };
    let b = Array1::from_shape_fn(nx * ny, |[idx]| truth[[idx / ny, idx % ny, 0]] + noise(idx));
    (truth, b)
}

fn denoise(regularization: RegularizationConfig, iterations: usize) -> Array3<f64> {
    let (_, b) = noisy_step();
    SirtReconstructor::new(regularized_sirt(regularization, iterations))
        .reconstruct(&identity_system(64), &b, (8, 8, 1))
        .unwrap()
        .image
}

fn error(image: &Array3<f64>) -> f64 {
    let (truth, _) = noisy_step();
    image
        .iter()
        .zip(truth.iter())
        .map(|(x, t)| (x - t).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// TV regularization denoises a noisy step image (A = I): the regularized
/// reconstruction has lower total variation and lower error than the
/// unregularized one, which reproduces the noisy data (kwavers#1386).
#[test]
fn sirt_total_variation_denoises_noisy_reconstruction() {
    let plain = denoise(RegularizationConfig::none(), 200);
    let tv = denoise(RegularizationConfig::none().with_tv(0.05), 200);
    assert!(anisotropic_tv(&tv) < 0.75 * anisotropic_tv(&plain));
    assert!(
        error(&tv) < 0.7 * error(&plain),
        "{} vs {}",
        error(&tv),
        error(&plain)
    );
}

/// The forward-backward TV step (Combettes & Wajs 2005, Multiscale Model.
/// Simul. 4(4):1168, eq. 3.6) converges at the default ε and at weights
/// where the explicit smoothed-TV gradient step, stable only for
/// λ·w·8/√ε < 2, cycled with period 2 (measured before the fix:
/// ‖x₂₀₀ − x₁₉₉‖∞ ≈ 0.4 and error 1.43 vs 0.67 unregularized at w = 0.2;
/// after: change 0 and error 0.30 at w = 0.05, 0.41 at w = 0.2).
#[test]
fn sirt_total_variation_converges_at_default_epsilon_and_large_weight() {
    let plain = error(&denoise(RegularizationConfig::none(), 200));
    for weight in [0.05, 0.2] {
        let config = RegularizationConfig::none().with_tv(weight);
        assert_eq!(
            config.tv_epsilon,
            RegularizationConfig::default().tv_epsilon
        );
        let last = denoise(config, 200);
        let before = denoise(config, 199);
        let change = last
            .iter()
            .zip(before.iter())
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(change < 1e-6, "w = {weight}: successive change {change}");
        assert!(
            error(&last) <= plain,
            "w = {weight}: {} > {plain}",
            error(&last)
        );
    }
}

/// The TV proximal step couples all three axes: a noisy 4×4×4 volume with a
/// step along z converges (successive change → 0) to a lower error than the
/// unregularized reconstruction, which reproduces the noisy data.
#[test]
fn sirt_total_variation_converges_on_a_3d_grid() {
    let shape = [4, 4, 4];
    let n = 64;
    let truth = |idx: usize| if idx % 4 < 2 { 0.0 } else { 1.0 };
    let b = Array1::from_shape_fn(n, |[idx]| {
        let x = (idx as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
        truth(idx) + 0.3 * (x - x.floor() - 0.5)
    });
    let run = |weight: f64, iterations| {
        let config = regularized_sirt(RegularizationConfig::none().with_tv(weight), iterations);
        SirtReconstructor::new(config)
            .reconstruct(&identity_system(n), &b, (shape[0], shape[1], shape[2]))
            .unwrap()
            .image
    };
    let error = |image: &Array3<f64>| {
        let mut sum = 0.0;
        for (idx, value) in image.iter().enumerate() {
            sum += (value - truth(idx)).powi(2);
        }
        sum.sqrt()
    };
    let (last, before) = (run(0.05, 200), run(0.05, 199));
    let change = last
        .iter()
        .zip(before.iter())
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(change < 1e-6, "successive change {change}");
    // Measured: error 0.35 vs 0.67 unregularized.
    assert!(error(&last) < 0.6 * error(&run(0.0, 200)));
}

/// The penalty step is not preconditioned, so with A = s·I the fixed point
/// is `x = b/(s·(1 + w))`: the regularized solution is scale-equivariant
/// like unregularized SIRT (A → αA, b → αb leaves x unchanged). With A = 10I,
/// w = 0.25 this is b/12.5, not the b/(s + w) of an R-weighted objective.
#[test]
fn sirt_tikhonov_weight_is_relative_to_the_preconditioned_data_term() {
    let b = Array1::from_vec([3], vec![1.0, -2.0, 3.0]).unwrap();
    let weight = 0.25;
    let a = identity_system(3).mapv(|value| 10.0 * value);
    let config = regularized_sirt(RegularizationConfig::none().with_tikhonov(weight), 200);
    let result = SirtReconstructor::new(config)
        .reconstruct(&a, &b, (3, 1, 1))
        .unwrap();
    for (actual, &data) in result.image.iter().zip(b.iter()) {
        assert!((actual - data / 12.5).abs() < 1e-12, "{actual} vs {data}");
    }
}

/// ART with an active regularizer: with A = I one sweep moves x to
/// x + λ(b − x), so the regularized fixed point is again b/(1 + w).
#[test]
fn art_tikhonov_regularizes_the_iterate() {
    let b = Array1::from_vec([3], vec![2.0, -1.0, 0.5]).unwrap();
    let weight = 0.5;
    let config =
        regularized_sirt(RegularizationConfig::none().with_tikhonov(weight), 200).with_art();
    let result = SirtReconstructor::new(config)
        .reconstruct(&identity_system(3), &b, (3, 1, 1))
        .unwrap();
    for (actual, &data) in result.image.iter().zip(b.iter()) {
        assert!(
            (actual - data / (1.0 + weight)).abs() < 1e-12,
            "{actual} vs {data}"
        );
    }
}
