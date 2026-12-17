//! A constructed FDTD solver keeps the timestep it was built for (#1762).
//!
//! The spectral phase factors `κ = sinc(c_ref·dt·|k|/2)` (Treeby & Cox 2010,
//! J. Biomed. Opt. 15(2) 021314, Eq. 11), the k-Wave source scaling and the
//! dynamic-source clock `t = n·dt` are all built for the construction step;
//! a retimed leapfrog step combined them with another `dt`.

use std::sync::{Arc, Mutex};

use crate::forward::fdtd::config::{FdtdConfig, KSpaceCorrectionMode};
use crate::forward::fdtd::solver::FdtdSolver;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_signal::{NullSignal, Signal};
use kwavers_source::{GridSource, Source};
use leto::Array3;

const DX: f64 = 1.0e-3;

/// The issue's fixture: 16 × 3 × 3, staggered spectral leapfrog,
/// `p = cos(2π·5x/16)` Pa, zero velocity.
fn spectral_solver(dt: f64) -> FdtdSolver {
    let grid = Grid::new(16, 3, 3, DX, DX, DX).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        kspace_correction: KSpaceCorrectionMode::Spectral,
        dt,
        nt: 4,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();
    for i in 0..16 {
        let p = (2.0 * std::f64::consts::PI * 5.0 * i as f64 / 16.0).cos();
        for j in 0..3 {
            for k in 0..3 {
                solver.fields.p[[i, j, k]] = p;
            }
        }
    }
    solver
}

/// **Regression (#1762): a spectral leapfrog solver refuses a new step.**
///
/// Initialized at 100 ns and set to 200 ns, the solver used to step with
/// 100 ns phase factors (0.0076 Pa off a fresh 200 ns solver after one step).
/// The step is now refused before any field, source or sensor is touched,
/// and a fresh 200 ns solver is the supported way to change the step.
#[test]
fn retimed_spectral_leapfrog_is_refused_before_any_side_effect() {
    let mut retimed = spectral_solver(1.0e-7);
    let p0 = retimed.fields.p.clone();
    retimed.config.dt = 2.0e-7;
    let err = retimed
        .step_forward()
        .expect_err("a step other than the construction step must be refused");
    assert!(err.to_string().contains("dt"), "{err}");
    assert_eq!(retimed.time_step_index, 0);
    assert!(retimed.fields.p.iter().eq(p0.iter()));
    assert!(retimed.fields.ux.iter().all(|&u| u == 0.0));

    // Restoring the construction step steps normally.
    retimed.config.dt = 1.0e-7;
    retimed.step_forward().unwrap();
    assert_eq!(retimed.time_step_index, 1);

    let mut fresh = spectral_solver(2.0e-7);
    fresh.step_forward().unwrap();
    assert_eq!(fresh.time_step_index, 1);
}

/// A pressure source that records every time it is evaluated at.
#[derive(Debug)]
struct ClockProbe {
    seen: Mutex<Vec<f64>>,
    signal: NullSignal,
}

impl Source for ClockProbe {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = Array3::zeros([grid.nx, grid.ny, grid.nz]);
        mask[[4, 4, 4]] = 1.0;
        mask
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.seen.lock().unwrap().push(t);
        0.0
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        Vec::new()
    }

    fn signal(&self) -> &dyn Signal {
        &self.signal
    }
}

/// **Regression (#1762): the dynamic-source clock is never re-based.**
///
/// The clock is `t = n·dt`. After two 50 ns steps a switch to 100 ns used to
/// evaluate the source at `2 × 100 ns = 200 ns` instead of the elapsed
/// 100 ns. The switch is refused without evaluating the source, and the
/// next step at the construction step sees `t = 2 × 50 ns`.
#[test]
fn retimed_leapfrog_never_rebases_the_source_clock() {
    let grid = Grid::new(8, 8, 8, DX, DX, DX).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let dt = 5.0e-8;
    let config = FdtdConfig {
        spatial_order: 2,
        dt,
        nt: 4,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();
    let probe = Arc::new(ClockProbe {
        seen: Mutex::new(Vec::new()),
        signal: NullSignal::new(),
    });
    solver.add_source_arc(probe.clone()).unwrap();
    solver.step_forward().unwrap();
    solver.step_forward().unwrap();
    let evaluations = probe.seen.lock().unwrap().len();

    solver.config.dt = 2.0 * dt;
    assert!(solver.step_forward().is_err());
    assert_eq!(solver.time_step_index, 2);
    assert_eq!(probe.seen.lock().unwrap().len(), evaluations);

    solver.config.dt = dt;
    solver.step_forward().unwrap();
    let seen = probe.seen.lock().unwrap();
    let last = seen.last().copied().unwrap();
    assert!(
        (last - 2.0 * dt).abs() <= 1e-24,
        "clock {last} vs {}",
        2.0 * dt
    );
}
