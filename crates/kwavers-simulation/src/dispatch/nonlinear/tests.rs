//! Westervelt dispatch excitation (#1290).
//!
//! Before the fix `p0` became `NullSignal` point sources of amplitude zero and
//! the field was never seeded, so every run recorded zero pressure.

use crate::configs::NonlinearConfig;
use crate::dispatch::test_support::request;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use crate::SimulationRunner;
use kwavers_core::error::KwaversError;
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_solver::config::SolverType;
use kwavers_source::GridSource;

const N: usize = 48;
const DX: f64 = 1.0e-4;
const C0: f64 = 1500.0;
const CENTRE: usize = N / 2;
/// Sensor offset along x, in cells.
const OFFSET: usize = 8;
/// About 16 cells of travel: past the sensor, before the reflection from the
/// Westervelt ghost layer (24 cells out, 40 back) or PSTD's periodic image
/// (40 cells) arrives.
const STEPS: usize = 80;

fn dt() -> f64 {
    0.2 * DX / C0
}

/// A 1 Pa Gaussian, three cells wide: linear, so the Westervelt run must
/// match linear propagation of the same initial value.
fn gaussian_p0() -> leto::Array3<f64> {
    let sigma = 3.0;
    leto::Array3::from_shape_fn([N, N, N], |[i, j, k]| {
        let r2 = [i, j, k]
            .iter()
            .map(|&n| (n as f64 - CENTRE as f64).powi(2))
            .sum::<f64>();
        (-0.5 * r2 / (sigma * sigma)).exp()
    })
}

fn run_ivp(solver_type: SolverType) -> SimulationRunResult {
    let grid = Grid::new(N, N, N, DX, DX, DX).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, C0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default().with_enabled();
    let mut sensors = leto::Array3::from_elem([N, N, N], false);
    sensors[[CENTRE, CENTRE, CENTRE]] = true;
    sensors[[CENTRE + OFFSET, CENTRE, CENTRE]] = true;
    let req = SimulationRunRequest {
        solver_type,
        time_steps: STEPS,
        dt: dt(),
        grid_source: GridSource {
            p0: Some(gaussian_p0()),
            ..GridSource::new_empty()
        },
        sensor_mask: Some(sensors),
        ..request(&grid, &medium, &nonlinear)
    };
    SimulationRunner::run(&req, Vec::new()).expect("run")
}

fn row(result: &SimulationRunResult, r: usize) -> Vec<f64> {
    (0..result.sensor_data.shape()[1])
        .map(|c| result.sensor_data[[r, c]])
        .collect()
}

/// `p0` is the recorded pressure at `t = 0`, and the outgoing spherical pulse
/// at the offset sensor matches the linear PSTD solution of the same
/// initial-value problem (Pearson r and peak within the FD scheme's error).
#[test]
fn p0_seeds_the_westervelt_field_and_propagates_as_linear_acoustics() {
    let westervelt = run_ivp(SolverType::Nonlinear);
    assert_eq!(westervelt.sensor_data.shape(), [2, STEPS]);
    assert!((westervelt.sensor_data[[0, 0]] - 1.0).abs() < 1e-12);

    let pstd = run_ivp(SolverType::PSTD);
    let (w, p) = (row(&westervelt, 1), row(&pstd, 1));
    let peak = |v: &[f64]| v.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    assert!(
        peak(&w) > 0.05,
        "the pulse must reach the sensor: {}",
        peak(&w)
    );
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (mw, mp) = (mean(&w), mean(&p));
    let cov: f64 = w.iter().zip(&p).map(|(a, b)| (a - mw) * (b - mp)).sum();
    let var = |v: &[f64], m: f64| v.iter().map(|a| (a - m).powi(2)).sum::<f64>();
    let pearson = cov / (var(&w, mw) * var(&p, mp)).sqrt();
    assert!(pearson > 0.995, "Pearson r = {pearson}");
    assert!(
        (peak(&w) / peak(&p) - 1.0).abs() < 0.03,
        "peak {} against PSTD {}",
        peak(&w),
        peak(&p)
    );
}

/// Time-varying sources and an initial velocity are refused by name rather
/// than dropped.
#[test]
fn time_varying_sources_are_refused() {
    let grid = Grid::new(8, 8, 8, DX, DX, DX).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, C0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default().with_enabled();
    let mut mask = leto::Array3::zeros([8, 8, 8]);
    mask[[4, 4, 4]] = 1.0;
    let req = SimulationRunRequest {
        solver_type: SolverType::Nonlinear,
        time_steps: 3,
        dt: dt(),
        grid_source: GridSource {
            p_mask: Some(mask),
            p_signal: Some(leto::Array2::zeros([1, 3])),
            ..GridSource::new_empty()
        },
        ..request(&grid, &medium, &nonlinear)
    };
    let error = super::run(&req).expect_err("refused");
    assert!(
        matches!(error, KwaversError::FeatureNotAvailable(ref m) if m.contains("p_mask, p_signal")),
        "{error}"
    );

    let plain = SimulationRunRequest {
        grid_source: GridSource::new_empty(),
        ..req
    };
    let source = kwavers_source::PointSource::new(
        (4.0 * DX, 4.0 * DX, 4.0 * DX),
        std::sync::Arc::new(kwavers_signal::SineWave::new(1.0e6, 1.0, 0.0)),
    );
    let error = SimulationRunner::run(&plain, vec![Box::new(source)]).expect_err("refused");
    assert!(
        matches!(error, KwaversError::FeatureNotAvailable(ref m) if m.contains("dynamic source")),
        "{error}"
    );
}
