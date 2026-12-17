//! Issue #1243: `Source::amplitude` must be evaluated exactly once per
//! source per step in KSpaceFirstOrder (the trait contract states it is
//! "called once per time step"). Before the fix, both source passes
//! sampled every dynamic source before dispatching on its type: the
//! velocity pass discarded the value for pressure sources and the
//! pressure pass discarded it for velocity sources, so a stateful
//! (e.g. counting) source saw 2 calls per step — and for pressure
//! sources the two calls were at different times (unshifted in the
//! velocity pass, time-shifted in the pressure pass).

use super::*;
use kwavers_signal::{NullSignal, Signal};
use kwavers_source::{Source, SourceField};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Dynamic source whose `amplitude` counts its own evaluations.
#[derive(Debug)]
struct CountingSource {
    calls: Arc<AtomicUsize>,
    field: SourceField,
    signal: NullSignal,
}

impl Source for CountingSource {
    fn create_mask(&self, grid: &Grid) -> leto::Array3<f64> {
        let mut mask = leto::Array3::<f64>::zeros([grid.nx, grid.ny, grid.nz]);
        mask[[grid.nx / 2, 0, 0]] = 1.0;
        mask
    }

    fn amplitude(&self, _t: f64) -> f64 {
        self.calls.fetch_add(1, Ordering::SeqCst);
        1.0
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        Vec::new()
    }

    fn signal(&self) -> &dyn Signal {
        &self.signal
    }

    fn source_type(&self) -> SourceField {
        self.field
    }
}

fn counting_solver(
    field: SourceField,
    nx: usize,
    ny: usize,
    nz: usize,
) -> (PSTDSolver, Arc<AtomicUsize>) {
    let dx = 2.0e-4;
    let dt = 0.2 * dx / 1500.0;
    let grid = Grid::new(nx, ny, nz, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let config = PSTDConfig {
        dt,
        nt: 4,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        kspace_method: KSpaceMethod::KSpaceFirstOrder,
        ..Default::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    solver
        .add_source_arc(Arc::new(CountingSource {
            calls: Arc::clone(&calls),
            field,
            signal: NullSignal::new(),
        }))
        .unwrap();
    (solver, calls)
}

fn step_three_and_count(solver: &mut PSTDSolver, calls: &Arc<AtomicUsize>) -> usize {
    for _ in 0..3 {
        solver.step_forward().unwrap();
    }
    calls.load(Ordering::SeqCst)
}

#[test]
fn pressure_source_amplitude_sampled_once_per_step() {
    let (mut solver, calls) = counting_solver(SourceField::Pressure, 24, 1, 1);
    assert_eq!(
        step_three_and_count(&mut solver, &calls),
        3,
        "pressure source: amplitude must be sampled once per step"
    );
}

#[test]
fn velocity_source_amplitude_sampled_once_per_step() {
    for field in [
        SourceField::VelocityX,
        SourceField::VelocityY,
        SourceField::VelocityZ,
    ] {
        let (mut solver, calls) = counting_solver(field, 12, 3, 3);
        assert_eq!(
            step_three_and_count(&mut solver, &calls),
            3,
            "{field:?} source: amplitude must be sampled once per step"
        );
    }
}

#[test]
fn pressure_source_amplitude_sampled_once_per_step_with_time_shift() {
    let (mut solver, calls) = counting_solver(SourceField::Pressure, 24, 1, 1);
    solver.source_time_shift_samples = 2;
    assert_eq!(
        step_three_and_count(&mut solver, &calls),
        3,
        "time-shifted pressure source: amplitude must be sampled once per step"
    );
}
