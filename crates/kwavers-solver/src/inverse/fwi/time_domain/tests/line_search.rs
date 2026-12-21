//! The FWI drivers' line search on the full objective `Φ = J + R`
//! (kwavers#1876 item 3).
//!
//! The drivers descend `∇Φ = ∇J + ∇R`, so their line search must accept a
//! step only on decrease of `Φ` itself. Before the fix it compared data
//! misfits alone: from a homogeneous start the first search direction is the
//! (rough) misfit gradient, and a step along it that lowers `J` can raise a
//! strong smoothness prior by far more, so the accepted iterate had a larger
//! `Φ` than the start (Nocedal & Wright 2006, eq. 3.4: sufficient decrease
//! is a condition on the objective being minimized).

use super::super::gradient::TV_EPSILON;
use super::super::prior_graphs::regularization_graph;
use super::super::{FwiEngine, FwiGeometry, FwiProcessor};
use crate::inverse::seismic::parameters::{
    FwiParameters, RegularizationParameters, RegularizationWeight,
};
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_grid::Grid;
use kwavers_math::inverse_problems::{smoothness_energy, tv_energy};
use kwavers_source::{GridSource, SourceMode};
use leto::{Array2, Array3};

const N: usize = 12;
const DX: f64 = 1e-3;
const NT: usize = 80;
const DT: f64 = 1e-7;
/// Initial trial step [m/s] (the normalized direction has max-norm 1).
const STEP: f64 = 20.0;

/// One source at `(2, 6, 6)`, a receiver plane at `x = 9`, a smooth +100 m/s
/// slab between them (the transmission setup of `tests::gradient`).
struct Case {
    grid: Grid,
    geometry: FwiGeometry,
    observed: Array2<f64>,
    start: Array3<f64>,
}

fn case() -> Case {
    let grid = match Grid::new(N, N, N, DX, DX, DX) {
        Ok(grid) => grid,
        Err(e) => panic!("grid: {e}"),
    };
    let dims = (N, N, N);
    let mut p_mask = Array3::from_elem(dims, 0.0_f64);
    p_mask[[2, 6, 6]] = 1.0;
    let mut p_signal = Array2::zeros((1, NT));
    for t in 0..20 {
        let phase = (t as f64) * 0.35;
        p_signal[[0, t]] = (-phase * phase * 0.25).exp() * (2.0 * phase).sin();
    }
    let source = GridSource {
        p0: None,
        u0: None,
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: SourceMode::Additive,
        u_mask: None,
        u_signal: None,
        u_mode: SourceMode::default(),
        u_tone: None,
    };
    let sensor_mask = Array3::from_shape_fn(dims, |[i, j, k]| {
        i == 9 && (3..9).contains(&j) && (3..9).contains(&k)
    });
    let geometry = FwiGeometry::new(source, sensor_mask);
    let c0 = SOUND_SPEED_WATER_SIM;
    let true_model = Array3::from_shape_fn(dims, |[i, j, k]| {
        let inside = (2..N - 2).contains(&i) && (2..N - 2).contains(&j) && (2..N - 2).contains(&k);
        if inside {
            c0 + 100.0 * (-((i as f64 - 6.5).powi(2)) / 0.98).exp()
        } else {
            c0
        }
    });
    let observed = match processor(0.0, 1).generate_synthetic_data(&true_model, &geometry, &grid) {
        Ok(data) => data,
        Err(e) => panic!("observed data: {e}"),
    };
    Case {
        grid,
        geometry,
        observed,
        start: Array3::from_elem(dims, c0),
    }
}

fn parameters(regularization: RegularizationParameters, max_iterations: usize) -> FwiParameters {
    FwiParameters {
        nt: NT,
        dt: DT,
        frequency: 5e5,
        step_size: STEP,
        max_iterations,
        regularization,
        ..FwiParameters::default()
    }
}

fn smoothness_only(w: f64) -> RegularizationParameters {
    RegularizationParameters {
        tikhonov_weight: 0.0,
        tv_weight: RegularizationWeight::OFF,
        directional_tv_weight: RegularizationWeight::OFF,
        directional_tv_adaptive: false,
        smoothness_weight: if w > 0.0 {
            RegularizationWeight::PerCell(w)
        } else {
            RegularizationWeight::OFF
        },
    }
}

/// Default-engine (FDTD) processor whose only prior is a per-cell
/// smoothness weight `w` (0: none).
fn processor(w: f64, max_iterations: usize) -> FwiProcessor {
    FwiProcessor::new(parameters(smoothness_only(w), max_iterations)).with_engine(FwiEngine::Solver)
}

/// `Φ(m) = J(m) + (w/2) Σ |D m|²`, the prior evaluated on its own graph
/// (independently of the driver's prior list).
fn full_objective(
    processor: &FwiProcessor,
    case: &Case,
    model: &Array3<f64>,
    w: f64,
    frozen: Option<&Array3<bool>>,
) -> f64 {
    let misfit =
        match processor.compute_objective(model, &case.observed, &case.geometry, &case.grid) {
            Ok(misfit) => misfit,
            Err(e) => panic!("objective: {e}"),
        };
    let graph = match regularization_graph(model.shape(), [1.0; 3], frozen) {
        Ok(graph) => graph,
        Err(e) => panic!("graph: {e}"),
    };
    misfit + smoothness_energy(&graph, model.view(), w)
}

/// A smoothness weight with `w·STEP² = J₀`: a step of `STEP` along the
/// rough misfit gradient raises `R` about 30 times the whole misfit, while
/// a step of a few tenths of a m/s still lowers `Φ`.
fn dominant_weight(case: &Case) -> f64 {
    let j0 = full_objective(&processor(0.0, 1), case, &case.start, 0.0, None);
    assert!(j0 > 0.0, "start misfit must be non-zero: {j0:e}");
    j0 / (STEP * STEP)
}

/// Single-source steepest descent: one iteration must lower `Φ` (the old
/// misfit-only search accepted a step that halved `J` and raised `Φ`
/// 30-fold).
#[test]
fn single_source_step_lowers_the_full_objective() {
    let case = case();
    let w = dominant_weight(&case);
    let fwi = processor(w, 1);
    let phi0 = full_objective(&fwi, &case, &case.start, w, None);
    let model = match fwi.invert(&case.observed, &case.start, &case.geometry, &case.grid) {
        Ok(model) => model,
        Err(e) => panic!("invert: {e}"),
    };
    let phi1 = full_objective(&fwi, &case, &model, w, None);
    assert!(
        phi1 < phi0,
        "an FWI step raised the full objective: Φ₀ = {phi0:e}, Φ₁ = {phi1:e}"
    );
}

/// Masked multi-source descent (frozen voxels, frozen-graph prior): one
/// iteration must lower `Φ` and keep frozen voxels at their reference.
#[test]
fn masked_multi_source_step_lowers_the_full_objective() {
    let case = case();
    let w = dominant_weight(&case);
    // Start at the configured step. The strong prior needs more than five trials.
    let fwi = processor(w, 1);
    let frozen = Array3::from_shape_fn((N, N, N), |[i, _, _]| i >= N - 2);
    let phi0 = full_objective(&fwi, &case, &case.start, w, Some(&frozen));
    let shots = vec![(case.geometry.clone(), case.observed.clone())];
    let c0 = SOUND_SPEED_WATER_SIM;
    let model = match fwi.invert_multi_source_masked(
        &shots,
        &case.start,
        &case.start,
        &frozen,
        c0 - 300.0,
        c0 + 300.0,
        &case.grid,
    ) {
        Ok(model) => model,
        Err(e) => panic!("masked inversion: {e}"),
    };
    let phi1 = full_objective(&fwi, &case, &model, w, Some(&frozen));
    assert!(
        phi1 < phi0,
        "a masked FWI step raised the full objective: Φ₀ = {phi0:e}, Φ₁ = {phi1:e}"
    );
    for (value, &is_frozen) in model.iter().zip(frozen.iter()) {
        if is_frozen {
            assert_eq!(*value, c0, "frozen voxels keep their reference");
        }
    }
}

/// The exact self-adjoint engine's gradients are ~1e-18 here; the drivers'
/// max-norm normalization skipped them (an `ε` floor), so the step changed
/// nothing and steepest descent stalled at the start. Now one iteration
/// moves the model and lowers the misfit.
#[test]
fn self_adjoint_descent_moves_and_lowers_the_misfit() {
    let case = case();
    let fwi = FwiProcessor::new(parameters(smoothness_only(0.0), 1))
        .with_engine(FwiEngine::SecondOrderSelfAdjoint);
    let model = match fwi.invert(&case.observed, &case.start, &case.geometry, &case.grid) {
        Ok(model) => model,
        Err(e) => panic!("invert: {e}"),
    };
    let moved = model
        .iter()
        .zip(case.start.iter())
        .fold(0.0_f64, |a, (m, c)| a.max((m - c).abs()));
    let j0 = full_objective(&fwi, &case, &case.start, 0.0, None);
    let j1 = full_objective(&fwi, &case, &model, 0.0, None);
    assert!(moved > 0.0, "steepest descent did not move the model");
    assert!(
        j1 < j0,
        "the step must lower the misfit: J₀ = {j0:e}, J₁ = {j1:e}"
    );
}

/// Central difference `(f(ε) − f(−ε))/2ε`, Richardson-extrapolated to
/// `O(ε⁴)` as in `tests::gradient`.
fn fd_slope(f: impl Fn(f64) -> f64, eps: f64) -> f64 {
    let central = |e: f64| (f(e) - f(-e)) / (2.0 * e);
    (4.0 * central(eps / 2.0) - central(eps)) / 3.0
}

/// `∇Φ` of the driver's pass (the line search's directional derivative) is
/// the gradient of `Φ = J + R`: for the exact self-adjoint engine
/// `⟨∇Φ, v⟩` matches the finite-difference slope of `Φ` with every prior
/// active and weighted so each contributes like the misfit, and the pass's
/// `Φ` is the independently assembled objective. A slope from the smoothed
/// search gradient would miss here.
#[test]
fn full_objective_gradient_matches_finite_difference() {
    let case = case();
    let shape = [N, N, N];
    let spacing = [DX; 3];
    // A ramp keeps every difference |Dm| ≫ √ε (TV is smooth there).
    let start = Array3::from_shape_fn((N, N, N), |[i, j, k]| {
        let r2 = (i as f64 - 7.0).powi(2) + (j as f64 - 4.0).powi(2) + (k as f64 - 8.0).powi(2);
        SOUND_SPEED_WATER_SIM + 2.0 * i as f64 + j as f64 + k as f64 + 30.0 * (-r2 / 3.0).exp()
    });
    // A direction clear of the source column and of every face.
    let v = Array3::from_shape_fn((N, N, N), |[i, j, k]| {
        let clear = (4..N - 2).contains(&i) && (2..N - 2).contains(&j) && (2..N - 2).contains(&k);
        if clear {
            (-((i as f64 - 6.5).powi(2)) / 0.98).exp() * (j as f64 / N as f64)
        } else {
            0.0
        }
    });
    let along = |m: &Array3<f64>, s: f64| -> Array3<f64> {
        Array3::from_shape_fn((N, N, N), |p| m[p] + s * v[p])
    };
    let graph = |physical: bool, diagonal: bool| {
        let h = if physical { spacing } else { [1.0; 3] };
        let axis = match regularization_graph(shape, h, None) {
            Ok(graph) => graph,
            Err(e) => panic!("graph: {e}"),
        };
        if !diagonal {
            return axis;
        }
        match axis.with_face_diagonals() {
            Ok(graph) => graph,
            Err(e) => panic!("graph: {e}"),
        }
    };
    let (tv_graph, dtv_graph, smooth_graph) =
        (graph(true, false), graph(false, true), graph(false, false));
    let tikhonov = |m: &Array3<f64>| 0.5 * m.iter().map(|x| x * x).sum::<f64>();
    let tv = |m: &Array3<f64>| tv_energy(&tv_graph, m.view(), TV_EPSILON);
    let dtv = |m: &Array3<f64>| tv_energy(&dtv_graph, m.view(), TV_EPSILON);
    let smooth = |m: &Array3<f64>| smoothness_energy(&smooth_graph, m.view(), 1.0);

    let unregularized = FwiProcessor::new(parameters(smoothness_only(0.0), 1))
        .with_engine(FwiEngine::SecondOrderSelfAdjoint);
    let misfit = |m: &Array3<f64>| -> f64 {
        match unregularized.compute_objective(m, &case.observed, &case.geometry, &case.grid) {
            Ok(j) => j,
            Err(e) => panic!("objective: {e}"),
        }
    };
    let eps = 0.5;
    let dj = fd_slope(|s| misfit(&along(&start, s)), eps);
    assert!(dj.abs() > 0.0, "misfit slope must be non-trivial");
    // Each prior's weight makes its slope as large as the misfit's.
    let weight =
        |e: &dyn Fn(&Array3<f64>) -> f64| (dj / fd_slope(|s| e(&along(&start, s)), eps)).abs();
    let (w_t, w_tv, w_dtv, w_s) = (
        weight(&tikhonov),
        weight(&tv),
        weight(&dtv),
        weight(&smooth),
    );
    let fwi = FwiProcessor::new(parameters(
        RegularizationParameters {
            tikhonov_weight: w_t,
            tv_weight: RegularizationWeight::Physical(w_tv),
            directional_tv_weight: RegularizationWeight::PerCell(w_dtv),
            directional_tv_adaptive: false,
            smoothness_weight: RegularizationWeight::PerCell(w_s),
        },
        1,
    ))
    .with_engine(FwiEngine::SecondOrderSelfAdjoint);
    let phi = |m: &Array3<f64>| {
        misfit(m) + w_t * tikhonov(m) + w_tv * tv(m) + w_dtv * dtv(m) + w_s * smooth(m)
    };

    let priors = match fwi.priors(shape, 1.0, None, spacing) {
        Ok(priors) => priors,
        Err(e) => panic!("priors: {e}"),
    };
    let pass = match fwi.objective_and_gradient(
        &start,
        &case.observed,
        &case.geometry,
        &case.grid,
        &priors,
    ) {
        Ok(pass) => pass,
        Err(e) => panic!("pass: {e}"),
    };
    let phi0 = phi(&start);
    assert!(
        (pass.objective - phi0).abs() <= 1e-12 * phi0.abs(),
        "pass Φ = {:e}, assembled Φ = {phi0:e}",
        pass.objective
    );
    let slope: f64 = pass.gradient.iter().zip(v.iter()).map(|(g, d)| g * d).sum();
    let fd = fd_slope(|s| phi(&along(&start, s)), eps);
    let smoothed: f64 = pass
        .preconditioned
        .iter()
        .zip(v.iter())
        .map(|(g, d)| g * d)
        .sum();
    assert!(
        (slope / fd - 1.0).abs() < 1e-4,
        "⟨∇Φ, v⟩ = {slope:e} must match the FD slope {fd:e} of Φ"
    );
    assert!(
        (smoothed / fd - 1.0).abs() > 5e-3,
        "the smoothed search gradient ({smoothed:e}) must not pass for ∇Φ here"
    );
}

#[test]
fn default_priors_do_not_pull_a_constant_background_toward_zero() {
    let case = case();
    let fwi = FwiProcessor::new(parameters(RegularizationParameters::default(), 1));
    let priors = fwi
        .priors(case.start.shape(), 1.0, None, [DX; 3])
        .expect("valid prior graph");
    let mut gradient = Array3::zeros(case.start.shape());
    priors.add_gradient(&mut gradient, &case.start);
    assert!(gradient.iter().all(|g| *g == 0.0));
}
