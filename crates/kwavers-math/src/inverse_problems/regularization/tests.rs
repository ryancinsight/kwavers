//! Tests for regularization strategies.

use super::*;

#[test]
fn test_regularization_config_default() {
    let cfg = RegularizationConfig::default();
    assert_eq!(cfg.tikhonov_weight, 0.01);
    assert_eq!(cfg.tv_weight, 0.0);
    assert!(cfg.is_active());
}

#[test]
fn test_regularization_config_builder() {
    let cfg = RegularizationConfig::none()
        .with_tikhonov(0.05)
        .with_tv(0.02)
        .with_smoothness(0.01);

    assert_eq!(cfg.tikhonov_weight, 0.05);
    assert_eq!(cfg.tv_weight, 0.02);
    assert_eq!(cfg.smoothness_weight, 0.01);
    assert!(cfg.is_active());
}

#[test]
fn test_tikhonov_3d() {
    use leto::Array3;
    let mut gradient = Array3::zeros([3, 3, 3]);
    let model = Array3::ones((3, 3, 3));

    let cfg = RegularizationConfig::default().with_tikhonov(0.5);
    let regularizer = ModelRegularizer3D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert!(gradient[[1, 1, 1]] > 0.0);
}

#[test]
fn test_tv_3d_basic() {
    use leto::Array3;
    let mut gradient = Array3::zeros([3, 3, 3]);
    let model = Array3::zeros([3, 3, 3]);

    let cfg = RegularizationConfig::default().with_tv(0.1);
    let regularizer = ModelRegularizer3D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert_eq!(gradient[[1, 1, 1]], 0.0);
}

/// Smoothness adds the penalty gradient `w·L·m` of the model (a unit spike
/// gives `6w` at the spike and `−w` at its six neighbours). The old
/// expectation (`gradient < 1` for a spike in the *gradient* and a zero
/// model) encoded a Laplacian filter of the gradient, which penalises
/// nothing: the SIRT iterate then converged to the unregularized solution.
#[test]
fn test_smoothness_3d() {
    use leto::Array3;
    let mut gradient = Array3::zeros([5, 5, 5]);
    let mut model = Array3::zeros([5, 5, 5]);
    model[[2, 2, 2]] = 1.0;

    let cfg = RegularizationConfig::none().with_smoothness(0.1);
    let regularizer = ModelRegularizer3D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert!((gradient[[2, 2, 2]] - 0.6).abs() < 1e-15);
    for neighbour in [
        [1, 2, 2],
        [3, 2, 2],
        [2, 1, 2],
        [2, 3, 2],
        [2, 2, 1],
        [2, 2, 3],
    ] {
        assert!((gradient[neighbour] + 0.1).abs() < 1e-15);
    }
    assert!(gradient.iter().sum::<f64>().abs() < 1e-15);
}

#[test]
fn test_l1_3d() {
    use leto::Array3;
    let mut gradient = Array3::zeros([3, 3, 3]);
    let model = Array3::ones((3, 3, 3));

    let cfg = RegularizationConfig::default().with_l1(0.5);
    let regularizer = ModelRegularizer3D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert!(gradient[[1, 1, 1]] > 0.0);
}

#[test]
fn test_regularization_2d() {
    use leto::Array2;
    let mut gradient = Array2::zeros([3, 3]);
    let model = Array2::ones((3, 3));

    let cfg = RegularizationConfig::default().with_tikhonov(0.2);
    let regularizer = ModelRegularizer2D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert!(gradient[[1, 1]] > 0.0);
}

#[test]
fn test_regularization_1d() {
    use leto::Array1;
    let mut gradient = Array1::zeros(5);
    let model = Array1::ones(5);

    let cfg = RegularizationConfig::default().with_tikhonov(0.3);
    let regularizer = ModelRegularizer1D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert!(gradient[2] > 0.0);
}

#[test]
fn test_combined_regularization() {
    use leto::Array3;
    let mut gradient = Array3::zeros([5, 5, 5]);
    let model = Array3::ones((5, 5, 5));

    let cfg = RegularizationConfig::default()
        .with_tikhonov(0.01)
        .with_tv(0.01)
        .with_smoothness(0.01);

    let regularizer = ModelRegularizer3D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert!(gradient[[2, 2, 2]] > 0.0);
}

#[test]
fn test_no_regularization() {
    use leto::Array3;
    let mut gradient = Array3::ones((3, 3, 3));
    let model = Array3::ones((3, 3, 3));
    let original = gradient.clone();

    let cfg = RegularizationConfig::none();
    let regularizer = ModelRegularizer3D::new(cfg);
    regularizer.apply_to_gradient(&mut gradient, &model);

    assert_eq!(gradient, original);
}

/// `f64::max(NaN, 0.0)` is 0 and `NaN > 0.0` is false, so before
/// `validate` a NaN Tikhonov, L1 or TV weight silently disabled its penalty
/// (#1863 review, note 7).
#[test]
fn test_validate_rejects_non_finite_weights() {
    use kwavers_core::error::KwaversError;
    assert!(RegularizationConfig::default().validate().is_ok());
    assert!(RegularizationConfig::none()
        .with_tv(-1.0)
        .validate()
        .is_ok());
    let cases = [
        (
            RegularizationConfig::none().with_tikhonov(f64::NAN),
            "Tikhonov",
        ),
        (RegularizationConfig::none().with_tv(f64::INFINITY), "TV"),
        (
            RegularizationConfig::none().with_smoothness(f64::NEG_INFINITY),
            "smoothness",
        ),
        (RegularizationConfig::none().with_l1(f64::NAN), "L1"),
    ];
    for (config, name) in cases {
        match config.validate() {
            Err(KwaversError::InvalidInput(message)) => {
                assert!(message.starts_with(name), "{message}");
            }
            other => panic!("{name}: expected InvalidInput, got {other:?}"),
        }
    }
}

/// The public smoothness kernel adds `w·L·m` (Chambolle 2004, eq. 2.1, Neumann
/// edges): on `m = [0, 1, 3]`, `L·m = [−1, −1, 2]`, and a length-one axis adds
/// nothing, so a `1×3` grid gives the same rows as the 1-D line.
#[test]
fn add_smoothness_gradient_is_graph_laplacian() {
    let model = leto::Array2::from_shape_vec((1, 3), vec![0.0, 1.0, 3.0]).unwrap();
    let mut gradient = leto::Array2::<f64>::zeros((1, 3));
    add_smoothness_gradient(gradient.view_mut(), model.view(), 2.0);
    let expected = [-2.0, -2.0, 4.0];
    for (got, want) in gradient.iter().zip(expected) {
        assert!((got - want).abs() < 1e-12, "{got} != {want}");
    }
}

#[test]
#[should_panic(expected = "shapes differ")]
fn add_smoothness_gradient_rejects_shape_mismatch() {
    let model = leto::Array2::<f64>::zeros((2, 3));
    let mut gradient = leto::Array2::<f64>::zeros((3, 2));
    add_smoothness_gradient(gradient.view_mut(), model.view(), 1.0);
}
