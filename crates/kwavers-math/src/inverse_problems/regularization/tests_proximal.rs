//! Smoothness penalty gradient and separable proximal operators
//! (kwavers#1386, SIRT forward-backward step).

use super::{
    soft_threshold, GridGraph, ModelRegularizer1D, ModelRegularizer2D, ModelRegularizer3D,
    RegularizationConfig,
};
use leto::{Array1, Array2, Array3};

const WEIGHT: f64 = 0.3;

fn pseudo_random(seed: usize) -> f64 {
    let x = (seed as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
    x - x.floor()
}

/// `WEIGHT·½·Σ|D⁺m|²` over unit-spaced forward differences (Neumann edges).
fn smoothness_energy<const N: usize>(model: &leto::Array<f64, leto::VecStorage<f64>, N>) -> f64 {
    let shape = model.shape();
    let mut energy = 0.0;
    for (index, &value) in model.indexed_iter() {
        for axis in 0..N {
            if index[axis] + 1 < shape[axis] {
                let mut next = index;
                next[axis] += 1;
                energy += 0.5 * (model[next] - value).powi(2);
            }
        }
    }
    WEIGHT * energy
}

/// The energy is quadratic, so the central difference is exact up to roundoff.
fn assert_is_energy_gradient<const N: usize>(
    model: &leto::Array<f64, leto::VecStorage<f64>, N>,
    gradient: &leto::Array<f64, leto::VecStorage<f64>, N>,
) {
    let h = 1e-3;
    for (index, &analytic) in gradient.indexed_iter() {
        let (mut plus, mut minus) = (model.clone(), model.clone());
        plus[index] += h;
        minus[index] -= h;
        let numeric = (smoothness_energy(&plus) - smoothness_energy(&minus)) / (2.0 * h);
        assert!(
            (analytic - numeric).abs() < 1e-9,
            "cell {index:?}: analytic {analytic}, energy difference {numeric}"
        );
    }
}

#[test]
fn smoothness_adds_the_penalty_gradient_of_the_model() {
    let config = RegularizationConfig::none().with_smoothness(WEIGHT);

    let model = Array1::from_shape_fn([5], |[i]| pseudo_random(i));
    let mut gradient = Array1::zeros([5]);
    ModelRegularizer1D::new(config).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    assert_is_energy_gradient(&model, &gradient);

    let model = Array2::from_shape_fn([4, 3], |[i, j]| pseudo_random(3 * i + j));
    let mut gradient = Array2::zeros([4, 3]);
    ModelRegularizer2D::new(config).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    assert_is_energy_gradient(&model, &gradient);

    // A length-one axis contributes nothing (only the active axes couple).
    let model = Array3::from_shape_fn([3, 1, 4], |[i, _, k]| pseudo_random(4 * i + k));
    let mut gradient = Array3::zeros([3, 1, 4]);
    ModelRegularizer3D::new(config).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    assert_is_energy_gradient(&model, &gradient);
}

/// The checkerboard is the top eigenvector of the grid Laplacian on even
/// lengths; its Rayleigh quotient approaches but stays below `4d·w`.
#[test]
fn smoothness_lipschitz_bounds_the_penalty_hessian() {
    let config = RegularizationConfig::none().with_smoothness(WEIGHT);
    assert_eq!(
        config.smoothness_lipschitz(&GridGraph::unit([6, 1, 6]).unwrap()),
        8.0 * WEIGHT
    );
    assert_eq!(
        config.smoothness_lipschitz(&GridGraph::unit([6, 6, 6]).unwrap()),
        12.0 * WEIGHT
    );
    assert_eq!(
        RegularizationConfig::none().smoothness_lipschitz(&GridGraph::unit([6, 6, 6]).unwrap()),
        0.0
    );

    let model = Array3::from_shape_fn(
        [6, 6, 6],
        |[i, j, k]| {
            if (i + j + k) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        },
    );
    let mut gradient = Array3::zeros([6, 6, 6]);
    ModelRegularizer3D::new(config).apply_to_gradient(
        &mut gradient,
        &model,
        &GridGraph::unit(model.shape()).unwrap(),
    );
    let quotient = gradient
        .iter()
        .zip(model.iter())
        .map(|(g, m)| g * m)
        .sum::<f64>()
        / model.iter().map(|m| m * m).sum::<f64>();
    assert!(quotient > 0.8 * config.smoothness_lipschitz(&GridGraph::unit([6, 6, 6]).unwrap()));
    assert!(quotient < config.smoothness_lipschitz(&GridGraph::unit([6, 6, 6]).unwrap()));
}

/// Soft-thresholding minimises `½(u − v)² + t·|u|` (Parikh & Boyd 2014, §6.5.2).
#[test]
fn soft_threshold_is_the_l1_proximal_operator() {
    assert_eq!(soft_threshold(0.75, 0.25), 0.5);
    assert_eq!(soft_threshold(-0.75, 0.25), -0.5);
    assert_eq!(soft_threshold(0.2, 0.25), 0.0);
    assert_eq!(soft_threshold(-0.25, 0.25), 0.0);
}

/// The same operator serves `f32` pipelines (kwavers#1869): it agrees with
/// the `f64` result and maps NaN to zero.
#[test]
fn soft_threshold_is_generic_over_the_real_field() {
    assert_eq!(soft_threshold(0.75_f32, 0.25_f32), 0.5_f32);
    assert_eq!(soft_threshold(-3.0_f32, 0.5_f32), -2.5_f32);
    assert_eq!(soft_threshold(0.1_f32, 0.5_f32), 0.0_f32);
    assert_eq!(soft_threshold(f32::NAN, 0.5_f32), 0.0_f32);
    for v in [-1.5_f32, -0.2, 0.0, 0.3, 2.25] {
        let wide = soft_threshold(f64::from(v), 0.25);
        assert_eq!(f64::from(soft_threshold(v, 0.25_f32)), wide);
    }
}

/// The elastic-net proximal operator `soft(v, τl)/(1 + τt)` minimises
/// `½(u − v)² + τ(t/2·u² + l·|u|)` (Parikh & Boyd 2014, §6.5.3): checked
/// against a dense scan of the objective.
#[test]
fn separable_proximal_minimises_the_elastic_net_objective() {
    let config = RegularizationConfig::none().with_tikhonov(3.5).with_l1(0.4);
    let step = 0.5;
    let objective =
        |u: f64, v: f64| 0.5 * (u - v).powi(2) + step * (0.5 * 3.5 * u * u + 0.4 * u.abs());
    for v in [-2.0, -0.3, -0.1, 0.0, 0.15, 0.9, 4.0] {
        let prox = config.separable_proximal(v, step);
        let best = (-4000..=4000)
            .map(|k| f64::from(k) * 1e-3)
            .fold(f64::INFINITY, |best, u| best.min(objective(u, v)));
        assert!(objective(prox, v) <= best + 1e-12, "v = {v}: prox {prox}");
    }
    assert_eq!(config.separable_proximal(0.15, step), 0.0);
    assert_eq!(config.tikhonov_scale(step), 1.0 / 2.75);
}
