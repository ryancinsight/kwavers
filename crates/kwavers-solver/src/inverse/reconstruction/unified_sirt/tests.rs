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
