//! The projected Armijo search on synthetic objectives (kwavers#1876 item 3).
//!
//! `Φ(m) = J(m) + R(m)` with `J = ½‖m − a‖²` and a strong first-order
//! smoothness `R` on a 1-D line: the misfit gradient alone points at the
//! rough target `a`, so a long step along it lowers `J` and raises `Φ`.

use super::{armijo_backtrack, steepest_descent_search, SearchStart, ARMIJO_C1};
use kwavers_core::error::KwaversResult;
use leto::Array3;

const LEN: usize = 16;
/// Smoothness weight: a step of 1 along the rough direction raises `R`
/// by about `W·Σ(Δp)²/2 ≈ 4W`, far above the `J` decrease (≤ ‖a − m₀‖²/2).
const W: f64 = 10.0;

fn target() -> Array3<f64> {
    Array3::from_shape_fn((LEN, 1, 1), |[i, _, _]| if i % 2 == 0 { 1.0 } else { -1.0 })
}

fn misfit(m: &Array3<f64>) -> f64 {
    let a = target();
    0.5 * m
        .iter()
        .zip(a.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
}

fn prior(m: &Array3<f64>) -> f64 {
    let v: Vec<f64> = m.iter().copied().collect();
    0.5 * W * v.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum::<f64>()
}

fn phi(m: &Array3<f64>) -> f64 {
    misfit(m) + prior(m)
}

fn misfit_gradient(m: &Array3<f64>) -> Array3<f64> {
    let a = target();
    Array3::from_shape_fn((LEN, 1, 1), |p| m[p] - a[p])
}

fn phi_gradient(m: &Array3<f64>) -> Array3<f64> {
    let mut g = misfit_gradient(m);
    for i in 0..LEN - 1 {
        let flux = W * (m[[i + 1, 0, 0]] - m[[i, 0, 0]]);
        g[[i, 0, 0]] -= flux;
        g[[i + 1, 0, 0]] += flux;
    }
    g
}

fn no_projection(_: &mut Array3<f64>) {}

fn evaluate(m: &Array3<f64>) -> KwaversResult<Option<f64>> {
    Ok(Some(phi(m)))
}

fn accepted_or_panic(
    result: KwaversResult<Option<super::AcceptedStep>>,
) -> Option<super::AcceptedStep> {
    match result {
        Ok(accepted) => accepted,
        Err(e) => panic!("line search: {e}"),
    }
}

/// The misfit-only direction at its full step lowers `J` but raises `Φ`:
/// the search rejects it, and the step it does accept satisfies Armijo on
/// `Φ` with the projected-step slope.
#[test]
fn misfit_decrease_that_raises_the_full_objective_is_rejected() {
    let m0 = Array3::<f64>::zeros((LEN, 1, 1));
    let p = misfit_gradient(&m0);
    let full = Array3::from_shape_fn((LEN, 1, 1), |q| m0[q] - p[q]);
    assert!(misfit(&full) < misfit(&m0), "precondition: J falls");
    assert!(phi(&full) > phi(&m0), "precondition: Φ rises");

    let gradient = phi_gradient(&m0);
    let start = SearchStart {
        model: &m0,
        objective: phi(&m0),
        gradient: &gradient,
    };
    let one = armijo_backtrack(&start, &p, 1.0, 1, &no_projection, &mut evaluate);
    assert!(
        accepted_or_panic(one).is_none(),
        "the Φ-raising step was accepted"
    );

    let accepted = accepted_or_panic(armijo_backtrack(
        &start,
        &p,
        1.0,
        20,
        &no_projection,
        &mut evaluate,
    ));
    let Some(accepted) = accepted else {
        panic!("no step found along a descent direction")
    };
    assert!(accepted.step < 1.0);
    let slope: f64 = gradient
        .iter()
        .zip(accepted.model.iter().zip(m0.iter()))
        .map(|(g, (x, y))| g * (x - y))
        .sum();
    assert!(slope < 0.0);
    assert_eq!(accepted.objective, phi(&accepted.model));
    assert!(accepted.objective <= ARMIJO_C1.mul_add(slope, start.objective));
}

/// The slope is the derivative along the projection arc: with bounds that
/// clamp part of the step, `Φ(P(m − αp)) − Φ(m)` approaches `σ(α)` as
/// `α → 0`, while the unprojected `−α⟨∇Φ, p⟩` does not.
#[test]
fn projected_slope_matches_finite_difference_along_the_arc() {
    // Half the voxels sit on the upper bound 0.5 and the direction pushes
    // them up; the projection holds them there.
    let m0 = Array3::from_shape_fn((LEN, 1, 1), |[i, _, _]| if i < LEN / 2 { 0.5 } else { 0.1 });
    let p = Array3::from_shape_fn((LEN, 1, 1), |[i, _, _]| -1.0 - 0.1 * i as f64);
    let clamp = |m: &mut Array3<f64>| m.iter_mut().for_each(|x| *x = x.min(0.5));
    let gradient = phi_gradient(&m0);
    for alpha in [1e-3, 1e-4, 1e-5] {
        let mut trial = Array3::from_shape_fn((LEN, 1, 1), |q| m0[q] - alpha * p[q]);
        clamp(&mut trial);
        let sigma = super::projected_slope(&gradient, &trial, &m0);
        let change = phi(&trial) - phi(&m0);
        let unprojected = -alpha
            * gradient
                .iter()
                .zip(p.iter())
                .map(|(g, d)| g * d)
                .sum::<f64>();
        assert!(
            (change / sigma - 1.0).abs() < 1e3 * alpha,
            "α = {alpha:e}: ΔΦ = {change:e}, σ = {sigma:e}"
        );
        assert!((change / unprojected - 1.0).abs() > 0.1);
    }
}

/// A preconditioned direction that is an ascent direction of `Φ` gives no
/// step; the search then descends along `−∇Φ` instead of the old
/// `m + α·g` fallback, and `Φ` falls.
#[test]
fn ascent_direction_falls_back_to_the_full_gradient() {
    let m0 = Array3::from_shape_fn((LEN, 1, 1), |[i, _, _]| 0.3 * (i as f64).sin());
    let gradient = phi_gradient(&m0);
    let ascent = Array3::from_shape_fn((LEN, 1, 1), |q| -gradient[q]);
    let start = SearchStart {
        model: &m0,
        objective: phi(&m0),
        gradient: &gradient,
    };
    let along_ascent = armijo_backtrack(&start, &ascent, 0.1, 10, &no_projection, &mut evaluate);
    assert!(accepted_or_panic(along_ascent).is_none());
    let accepted = accepted_or_panic(steepest_descent_search(
        &start,
        &ascent,
        0.1,
        10,
        &no_projection,
        &mut evaluate,
    ));
    let Some(accepted) = accepted else {
        panic!("the steepest-descent fallback found no step")
    };
    assert!(accepted.objective < start.objective);
    let g_max = gradient.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
    let expected =
        Array3::from_shape_fn((LEN, 1, 1), |q| m0[q] - accepted.step * gradient[q] / g_max);
    for (x, y) in accepted.model.iter().zip(expected.iter()) {
        assert!((x - y).abs() <= 1e-12, "fallback step is not along −∇Φ");
    }
}

#[test]
fn wolfe_brackets_both_sides_and_rejects_armijo_only_steps() {
    let model = Array3::from_elem((1, 1, 1), 1501.0);
    let gradient = Array3::from_elem(model.shape(), 1.0);
    let start = SearchStart {
        model: &model,
        gradient: &gradient,
        objective: 0.5,
    };
    let evaluate = |trial: &Array3<f64>| {
        let offset = trial[[0, 0, 0]] - 1500.0;
        let g = Array3::from_elem(model.shape(), offset);
        Ok(Some(super::super::inversion::Iteration {
            objective: 0.5 * offset * offset,
            smoothed: None,
            gradient: g,
        }))
    };
    let short = super::strong_wolfe(&start, &gradient, 0.01, 1, evaluate).expect("trial");
    assert!(short.is_none(), "small Armijo step fails curvature");
    for step in [0.01, 8.0] {
        let (accepted, pass) = super::strong_wolfe(&start, &gradient, step, 12, evaluate)
            .expect("search")
            .expect("bracketed minimum");
        assert!(accepted.objective <= 0.5 - ARMIJO_C1 * accepted.step);
        assert!(pass.gradient[[0, 0, 0]].abs() <= 0.9);
        assert_eq!(accepted.objective, pass.objective);
    }
}

#[test]
fn wolfe_does_not_claim_curvature_on_a_clipped_ray() {
    let model = Array3::from_elem((1, 1, 1), super::super::constraints::MIN_VELOCITY);
    let gradient = Array3::from_elem(model.shape(), 1.0);
    let start = SearchStart {
        model: &model,
        gradient: &gradient,
        objective: 1.0,
    };
    let step = super::strong_wolfe(&start, &gradient, 1.0, 12, |_| {
        panic!("an infeasible trial must not run the adjoint")
    })
    .expect("search");
    assert!(step.is_none());
}
