//! Total-variation gradient checks against finite differences of the
//! smoothed ROF functional (Rudin, Osher & Fatemi 1992; Vogel 2002 eq. 8.4).
//! Regression for kwavers#1382.

use super::{
    total_variation, GridGraph, ModelRegularizer2D, ModelRegularizer3D, RegularizationConfig,
};
use leto::{Array2, Array3};

const EPSILON: f64 = 1e-2;
const WEIGHT: f64 = 0.7;

/// Deterministic values in [0, 1) without a random-number dependency.
fn pseudo_random(seed: usize) -> f64 {
    let x = (seed as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
    x - x.floor()
}

fn tv_config() -> RegularizationConfig {
    RegularizationConfig::none()
        .with_tv(WEIGHT)
        .with_tv_epsilon(EPSILON)
}

/// Central difference of `WEIGHT · E` with respect to every cell.
fn assert_matches_finite_difference<const N: usize>(
    model: &leto::Array<f64, leto::VecStorage<f64>, N>,
    gradient: &leto::Array<f64, leto::VecStorage<f64>, N>,
) {
    let h = 1e-6;
    let graph = GridGraph::unit(model.shape()).unwrap();
    for (index, &analytic) in gradient.indexed_iter() {
        let mut plus = model.clone();
        plus[index] += h;
        let mut minus = model.clone();
        minus[index] -= h;
        let numeric = WEIGHT
            * (total_variation::tv_energy(&graph, plus.view(), EPSILON)
                - total_variation::tv_energy(&graph, minus.view(), EPSILON))
            / (2.0 * h);
        assert!(
            (analytic - numeric).abs() <= 1e-6 * (1.0 + numeric.abs()),
            "cell {index:?}: analytic {analytic}, finite difference {numeric}"
        );
    }
}

#[test]
fn tv_gradient_2d_matches_finite_difference() {
    let model = Array2::from_shape_fn([7, 6], |[i, j]| pseudo_random(i * 6 + j));
    let mut gradient = Array2::zeros([7, 6]);
    ModelRegularizer2D::new(tv_config()).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    assert_matches_finite_difference(&model, &gradient);
}

#[test]
fn tv_gradient_3d_matches_finite_difference() {
    let model = Array3::from_shape_fn([5, 4, 6], |[i, j, k]| {
        pseudo_random(100 + (i * 4 + j) * 6 + k)
    });
    let mut gradient = Array3::zeros([5, 4, 6]);
    ModelRegularizer3D::new(tv_config()).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    assert_matches_finite_difference(&model, &gradient);
}

/// A constant model is a TV minimiser, so its gradient is exactly zero; the
/// former 2-D self-coefficient 3 gave m/√ε here (5·10⁴ for m = 5, ε = 1e-8).
#[test]
fn tv_gradient_vanishes_on_constant_model() {
    let config = RegularizationConfig::none().with_tv(1.0);
    let model = Array2::from_elem([6, 6], 5.0);
    let mut gradient = Array2::zeros([6, 6]);
    ModelRegularizer2D::new(config).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    assert!(gradient.iter().all(|g| *g == 0.0));

    let model = Array3::from_elem([4, 4, 4], 5.0);
    let mut gradient = Array3::zeros([4, 4, 4]);
    ModelRegularizer3D::new(config).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    assert!(gradient.iter().all(|g| *g == 0.0));
}
