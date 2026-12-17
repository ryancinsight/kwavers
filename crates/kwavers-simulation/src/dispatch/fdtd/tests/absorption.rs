//! FDTD dispatch absorption (#1293).
//!
//! A one-way wave packet (`u = p/(ρc)`, the plane-wave relation, as in
//! `kwavers_solver::forward::cross_path_absorption_tests`) crosses two
//! interior sensors 10 mm apart before any wall reflection reaches them. The
//! loss between the sensors, normalised by the same lossless run, must be
//! the power law `α₀·f₀^y·d` (Szabo 1994, JASA 96(1), Eq. 1) and agree with
//! the PSTD dispatch for the same request. Before the fix the FDTD dispatch
//! propagated losslessly and measured 0 dB.

use crate::configs::NonlinearConfig;
use crate::dispatch::test_support::request;
use crate::types::SimulationRunRequest;
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_solver::config::SolverType;
use kwavers_source::GridSource;
use std::f64::consts::TAU;

const N: usize = 400;
const DX: f64 = 1.0e-4;
const C0: f64 = 1500.0;
const RHO0: f64 = 1000.0;
const SOURCE: usize = 60;
const NEAR: usize = 120;
const FAR: usize = 220;
/// 2 MHz: 7.5 cells per wavelength.
const F0: f64 = 2.0e6;
/// dB/(MHz^y cm) and exponent (y = 1 is singular for PSTD's dispersion term).
const ALPHA0: f64 = 0.75;
const GAMMA: f64 = 1.5;
const STEPS: usize = 700;

fn dt() -> f64 {
    0.3 * DX / C0
}

fn grid() -> Grid {
    Grid::new(N, 1, 1, DX, DX, DX).expect("valid grid")
}

fn medium(alpha0: f64, grid: &Grid) -> HomogeneousMedium {
    let mut medium = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, grid);
    medium
        .set_acoustic_properties(alpha0, GAMMA, 0.0)
        .expect("valid acoustic properties");
    medium
}

/// Gaussian-modulated packet, envelope 1.5 wavelengths, launched rightward.
fn launch() -> GridSource {
    let lambda = C0 / F0;
    let width = 1.5 * lambda;
    let mut p0 = leto::Array3::zeros([N, 1, 1]);
    let mut ux0 = leto::Array3::zeros([N, 1, 1]);
    for i in 0..N {
        let x = (i as f64 - SOURCE as f64) * DX;
        let p = (-0.5 * (x / width).powi(2)).exp() * (TAU * x / lambda).cos();
        p0[[i, 0, 0]] = p;
        ux0[[i, 0, 0]] = p / (RHO0 * C0);
    }
    GridSource {
        p0: Some(p0),
        u0: Some((
            ux0,
            leto::Array3::zeros([N, 1, 1]),
            leto::Array3::zeros([N, 1, 1]),
        )),
        ..GridSource::new_empty()
    }
}

/// Peak |p| at the far sensor over the near one.
fn far_over_near(solver_type: SolverType, alpha0: f64, nonlinear: &NonlinearConfig) -> f64 {
    let grid = grid();
    let medium = medium(alpha0, &grid);
    let mut sensors = leto::Array3::from_elem([N, 1, 1], false);
    sensors[[NEAR, 0, 0]] = true;
    sensors[[FAR, 0, 0]] = true;
    let req = SimulationRunRequest {
        solver_type,
        time_steps: STEPS,
        dt: dt(),
        grid_source: launch(),
        sensor_mask: Some(sensors),
        ..request(&grid, &medium, nonlinear)
    };
    let result = match solver_type {
        SolverType::FDTD => super::super::run(&req, Vec::new()),
        _ => crate::dispatch::pstd::run(&req, Vec::new()),
    }
    .expect("run");
    let peak = |row: usize| {
        (0..result.sensor_data.shape()[1])
            .map(|c| result.sensor_data[[row, c]].abs())
            .fold(0.0_f64, f64::max)
    };
    peak(1) / peak(0)
}

fn loss_db(solver_type: SolverType) -> f64 {
    let nonlinear = NonlinearConfig::default();
    let lossy = far_over_near(solver_type, ALPHA0, &nonlinear);
    let lossless = far_over_near(solver_type, 0.0, &nonlinear);
    -20.0 * (lossy / lossless).log10()
}

#[test]
fn an_absorbing_medium_attenuates_the_fdtd_run_as_the_power_law_and_pstd() {
    let distance_cm = (FAR - NEAR) as f64 * DX * 100.0;
    let expected = ALPHA0 * (F0 / 1.0e6).powf(GAMMA) * distance_cm;
    let fdtd = loss_db(SolverType::FDTD);
    let pstd = loss_db(SolverType::PSTD);
    // 5 % of the in-band loss: the relaxation fit holds to 0.2 % over its
    // decade, and the rest is the FDTD scheme at 7.5 points per wavelength
    // (3 % measured; PSTD lands within 0.5 %).
    assert!(
        (fdtd - expected).abs() < 0.05 * expected,
        "FDTD loss {fdtd:.3} dB, power law {expected:.3} dB, PSTD {pstd:.3} dB"
    );
    assert!(
        (fdtd - pstd).abs() < 0.05 * expected,
        "FDTD loss {fdtd:.3} dB against PSTD {pstd:.3} dB"
    );
}

/// A run-level coefficient (k-Wave's scalar `medium.alpha_coeff` on the run,
/// Python's `Simulation.set_alpha_coeff`) applies uniformly with the run's
/// `alpha_power` and outranks the medium, as PSTD's `AbsorptionMode::PowerLaw
/// { alpha_coeff: Some(_) }` does. On a lossless medium it must attenuate the
/// FDTD run as the same law carried by the medium, and as PSTD. Before the fix
/// the dispatch refused it with `FeatureNotAvailable`.
#[test]
fn a_run_level_alpha_coeff_attenuates_the_fdtd_run_as_pstd() {
    let distance_cm = (FAR - NEAR) as f64 * DX * 100.0;
    let expected = ALPHA0 * (F0 / 1.0e6).powf(GAMMA) * distance_cm;
    let run_level = NonlinearConfig::default()
        .with_alpha_coeff(ALPHA0)
        .with_alpha_power(GAMMA);
    let loss = |solver_type| {
        let lossy = far_over_near(solver_type, 0.0, &run_level);
        let lossless = far_over_near(solver_type, 0.0, &NonlinearConfig::default());
        -20.0 * (lossy / lossless).log10()
    };
    let fdtd = loss(SolverType::FDTD);
    let pstd = loss(SolverType::PSTD);
    let medium_carried = loss_db(SolverType::FDTD);
    // Same tolerance as the medium-carried test above.
    assert!(
        (fdtd - expected).abs() < 0.05 * expected,
        "FDTD loss {fdtd:.3} dB, power law {expected:.3} dB, PSTD {pstd:.3} dB"
    );
    assert!(
        (fdtd - pstd).abs() < 0.05 * expected,
        "FDTD loss {fdtd:.3} dB against PSTD {pstd:.3} dB"
    );
    // The run-level law and the same law on the medium feed the solver the
    // same fields, so the two FDTD runs agree to rounding.
    assert!(
        (fdtd - medium_carried).abs() < 1e-9 * expected,
        "run-level {fdtd:.6} dB against medium-carried {medium_carried:.6} dB"
    );
}
