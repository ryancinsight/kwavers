//! Sign and boundary contract of the FWI first-order smoothness regularizer
//! (kwavers#1870).
//!
//! The penalty is `R(m) = (w/2) Σ_c |D⁺m|²_c` with forward differences
//! (a per-cell weight, so the expectations are per cell) and no difference
//! across the last plane of each axis (the discrete Neumann boundary,
//! Chambolle 2004, J. Math. Imaging Vis. 20, eq. 2.1). Its gradient is
//! `w·D⁺ᵀD⁺m = −w·Δ_N m`, so a small descent step `m ← m − τ·∇R` must lower
//! `R` and flatten an isolated spike.

use super::super::prior_graphs::regularization_graph;
use super::super::FwiProcessor;
use crate::inverse::seismic::parameters::{
    FwiParameters, RegularizationParameters, RegularizationWeight,
};
use kwavers_math::inverse_problems::add_smoothness_gradient;
use leto::Array3;

const UNIT: [f64; 3] = [1.0; 3];

/// `L·m` on the unit-spaced FWI graph.
fn smoothness_gradient(model: &Array3<f64>) -> Array3<f64> {
    let graph = match regularization_graph(model.shape(), UNIT, None) {
        Ok(graph) => graph,
        Err(e) => panic!("graph: {e}"),
    };
    let mut gradient = Array3::zeros(model.shape());
    add_smoothness_gradient(&graph, gradient.view_mut(), model.view(), 1.0);
    gradient
}

const WEIGHT: f64 = 0.1;

/// `(w/2) Σ |D⁺m|²` with Neumann edges, evaluated independently of the
/// gradient kernel under test.
fn penalty(model: &Array3<f64>, weight: f64) -> f64 {
    let dims = model.shape();
    let mut sum = 0.0;
    for (p, &value) in model.indexed_iter() {
        for axis in 0..3 {
            if p[axis] + 1 < dims[axis] {
                let mut q = p;
                q[axis] += 1;
                let d = model[q] - value;
                sum += d * d;
            }
        }
    }
    0.5 * weight * sum
}

/// A processor whose only active prior is the smoothness term.
fn smoothness_only_processor() -> FwiProcessor {
    FwiProcessor::new(FwiParameters {
        regularization: RegularizationParameters {
            tikhonov_weight: 0.0,
            tv_weight: RegularizationWeight::OFF,
            directional_tv_weight: RegularizationWeight::OFF,
            directional_tv_adaptive: false,
            smoothness_weight: RegularizationWeight::PerCell(WEIGHT),
        },
        ..FwiParameters::default()
    })
}

/// Spike at an interior cell and a ramp touching the faces, so both the
/// interior stencil and the Neumann edge rows are exercised.
fn spiky_model(shape: (usize, usize, usize)) -> Array3<f64> {
    let mut model = Array3::<f64>::zeros(shape);
    let cells = match model.indexed_iter_mut() {
        Ok(cells) => cells,
        Err(e) => panic!("indexed iteration failed: {e}"),
    };
    for ([i, _j, k], value) in cells {
        *value = 0.05 * (i + k) as f64;
    }
    model[[shape.0 / 2, shape.1 / 2, shape.2 / 2]] += 1.0;
    model
}

/// Run one smoothness-only descent step through `apply_regularization` with a
/// zero data gradient and check that the penalty drops and the spike shrinks.
fn assert_step_smooths(shape: (usize, usize, usize)) {
    let processor = smoothness_only_processor();
    let model = spiky_model(shape);
    let centre = [shape.0 / 2, shape.1 / 2, shape.2 / 2];
    let zero = Array3::<f64>::zeros(shape);
    let grad = match processor.apply_regularization(&zero, &model, 1.0, None, UNIT) {
        Ok(g) => g,
        Err(e) => panic!("regularization failed: {e}"),
    };
    // Stable step: spectral radius of w·L is below 4·d·w (d active axes ≤ 3).
    let tau = 1.0 / (12.0 * WEIGHT);
    let mut stepped = model.clone();
    for (s, &g) in stepped.iter_mut().zip(grad.iter()) {
        *s -= tau * g;
    }
    let before = penalty(&model, WEIGHT);
    let after = penalty(&stepped, WEIGHT);
    assert!(
        after < before,
        "shape {shape:?}: smoothness step raised the penalty {before} -> {after}"
    );
    assert!(
        stepped[centre] < model[centre],
        "shape {shape:?}: spike grew {} -> {}",
        model[centre],
        stepped[centre]
    );
}

#[test]
fn smoothness_step_reduces_penalty_and_flattens_spike_3d() {
    assert_step_smooths((7, 6, 5));
}

/// Quasi-2-D grids (`ny = 1`) are the common FWI configuration; the y axis
/// carries no difference and must not switch the prior off.
#[test]
fn smoothness_step_reduces_penalty_and_flattens_spike_quasi_2d() {
    assert_step_smooths((9, 1, 8));
}

/// The kernel is the exact gradient of [`penalty`]: compare with central
/// finite differences at every cell, faces included.
#[test]
fn smoothness_gradient_matches_finite_difference_of_penalty() {
    let model = spiky_model((5, 4, 3));
    let analytic = smoothness_gradient(&model);
    let h = 1e-6;
    for (p, &g) in analytic.indexed_iter() {
        let mut plus = model.clone();
        plus[p] += h;
        let mut minus = model.clone();
        minus[p] -= h;
        let fd = (penalty(&plus, 1.0) - penalty(&minus, 1.0)) / (2.0 * h);
        assert!(
            (fd - g).abs() < 1e-6,
            "cell {p:?}: analytic {g}, finite difference {fd}"
        );
    }
}

/// A constant model is in the null space of `D⁺`, so the gradient vanishes
/// everywhere, boundary cells included.
#[test]
fn smoothness_gradient_vanishes_on_constant_model() {
    let model = Array3::<f64>::from_elem((4, 3, 5), 1500.0);
    let grad = smoothness_gradient(&model);
    assert!(grad.iter().all(|g| g.abs() < 1e-9));
}

/// A masked (transcranial) inversion freezes the skull; the smoothness prior
/// must couple only free voxels (kwavers#1876). On a uniform brain inside a
/// 2900 m/s skull shell, the unmasked prior pulls every brain voxel beside
/// the shell by `w·(1500 − 2900)` per skull neighbour; the masked one adds
/// nothing anywhere, and still smooths a spike inside the brain.
#[test]
fn masked_smoothness_does_not_couple_brain_to_skull() {
    let processor = smoothness_only_processor();
    let shape = (8, 1, 8);
    let shell = |i: usize, k: usize| i == 0 || k == 0 || i == 7 || k == 7;
    let mut model =
        Array3::from_shape_fn(shape, |[i, _, k]| if shell(i, k) { 2900.0 } else { 1500.0 });
    let frozen = Array3::from_shape_fn(shape, |[i, _, k]| shell(i, k));
    let zero = Array3::<f64>::zeros(shape);
    let regularize = |model: &Array3<f64>, mask: Option<&Array3<bool>>| match processor
        .apply_regularization(&zero, model, 1.0, mask, UNIT)
    {
        Ok(g) => g,
        Err(e) => panic!("regularization failed: {e}"),
    };
    let unmasked = regularize(&model, None);
    let pull = unmasked[[1, 0, 3]];
    assert!(
        (pull - WEIGHT * (1500.0 - 2900.0)).abs() < 1e-9,
        "unmasked pull {pull}"
    );
    let masked = regularize(&model, Some(&frozen));
    assert!(
        masked.iter().all(|g| g.abs() < 1e-12),
        "masked prior touched a uniform brain"
    );

    model[[3, 0, 4]] += 10.0;
    let masked = regularize(&model, Some(&frozen));
    assert!(
        (masked[[3, 0, 4]] - WEIGHT * 40.0).abs() < 1e-9,
        "{}",
        masked[[3, 0, 4]]
    );
    assert_eq!(masked[[0, 0, 4]], 0.0);
}
