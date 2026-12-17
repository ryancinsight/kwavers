//! Time base of the elastic dispatches (#1291).
//!
//! Every time-domain dispatch returns `time_steps` samples less the
//! `record_start_index - 1` leading samples it skips (k-Wave's 1-based
//! `sensor.record_start_index`; 0 and 1 both keep every sample), through
//! `trim_initial_recorder_sample`. The elastic dispatches must agree.

use crate::configs::NonlinearConfig;
use crate::dispatch::test_support::request;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_solver::config::SolverType;
use kwavers_source::GridSource;

const SHAPE: [usize; 3] = [8, 8, 8];

/// `dt * 11 / dt` is `11.000000000000002` at `dt = 1e-7`: the first `N` the
/// issue lists for which `ceil` adds a step.
const STEPS: usize = 11;
const DT: f64 = 1.0e-7;

fn run_with(
    solver_type: SolverType,
    record_start_index: usize,
    ivp_axis: Option<usize>,
    dispatch: fn(&SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult>,
) -> SimulationRunResult {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default();
    let mut u0 = leto::Array3::zeros(SHAPE);
    u0[[4, 4, 4]] = 1.0e-9;
    u0[[3, 4, 4]] = 0.5e-9;
    let mut sensors = leto::Array3::from_elem(SHAPE, false);
    sensors[[4, 4, 4]] = true;
    sensors[[5, 4, 4]] = true;
    let request = SimulationRunRequest {
        solver_type,
        time_steps: STEPS,
        dt: DT,
        grid_source: GridSource {
            p0: Some(u0),
            ..GridSource::new_empty()
        },
        sensor_mask: Some(sensors),
        record_start_index,
        elastic_ivp_axis: ivp_axis,
        ..request(&grid, &medium, &nonlinear)
    };
    dispatch(&request).expect("elastic run")
}

fn columns(a: &leto::Array2<f64>, from: usize) -> Vec<f64> {
    let [rows, cols] = a.shape();
    (0..rows)
        .flat_map(|r| (from..cols).map(move |c| (r, c)))
        .map(|(r, c)| a[[r, c]])
        .collect()
}

/// The record holds exactly `time_steps` samples, not `ceil(dt·N/dt) = N+1`,
/// and `record_start_index = 4` drops the first three of them, leaving the
/// same tail. Before the fix the record had 12 columns and the trim was
/// ignored (12 columns again).
fn assert_time_base(
    solver_type: SolverType,
    ivp_axis: Option<usize>,
    dispatch: fn(&SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult>,
) {
    let full = run_with(solver_type, 0, ivp_axis, dispatch);
    assert_eq!(full.sensor_data.shape(), [2, STEPS]);
    let first = run_with(solver_type, 1, ivp_axis, dispatch);
    assert_eq!(first.sensor_data, full.sensor_data);

    let trimmed = run_with(solver_type, 4, ivp_axis, dispatch);
    assert_eq!(trimmed.sensor_data.shape(), [2, STEPS - 3]);
    assert_eq!(
        columns(&trimmed.sensor_data, 0),
        columns(&full.sensor_data, 3)
    );
    for (t, f) in [
        (&trimmed.ux_data, &full.ux_data),
        (&trimmed.uy_data, &full.uy_data),
        (&trimmed.uz_data, &full.uz_data),
    ] {
        let (t, f) = (t.as_ref().expect("trimmed"), f.as_ref().expect("full"));
        assert_eq!(f.shape(), [2, STEPS]);
        assert_eq!(columns(t, 0), columns(f, 3));
    }
    assert!(
        full.sensor_data.iter().any(|v| v.abs() > 0.0),
        "the initial displacement must reach the sensors"
    );
}

#[test]
fn elastic_records_time_steps_samples_and_honours_record_start() {
    assert_time_base(SolverType::Elastic, None, super::run);
}

#[test]
fn elastic_pstd_honours_record_start() {
    assert_time_base(
        SolverType::ElasticPSTD,
        Some(2),
        crate::dispatch::elastic_pstd::run,
    );
}
