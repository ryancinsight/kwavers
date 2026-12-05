//! Lossless normal-incidence propagation through CT-derived fluid media.
//! The first transmitted pulse is isolated from exterior boundary returns.

use super::{leto_request, SimulationRunner};
use crate::types::SimulationRunRequest;
use aequitas::systems::si::quantities::ReciprocalLength;
use kwavers_core::constants::hu_mapping::HuAcousticModel;
use kwavers_grid::Grid;
use kwavers_medium::{CtMediumBuilder, HomogeneousMedium};
use kwavers_solver::config::SolverType;
use kwavers_source::GridSource;
use leto::Array3;

const WATER_SPEED: f64 = 1500.0;
const DOMAIN_LENGTH: f64 = 0.032;
const SOURCE_X: f64 = 0.010;
const INTERFACE_X: f64 = 0.016;
const SENSOR_X: f64 = 0.018;
const SIGMA: f64 = 0.00045;
const END_TIME: f64 = 14e-6;

fn transmitted_peak(nx: usize, layer_hu: f64, layer_speed: f64) -> f64 {
    let dx = DOMAIN_LENGTH / nx as f64;
    let grid = Grid::new(nx, 1, 1, dx, dx, dx).expect("one-dimensional grid");
    let mut ct = Array3::zeros([nx, 1, 1]);
    for i in nx / 2..nx {
        ct[[i, 0, 0]] = layer_hu;
    }
    let mut points = *HuAcousticModel::default().points();
    for point in &mut points {
        point.properties.reference_loss = ReciprocalLength::from_base(0.0);
    }
    let calibration = HuAcousticModel::new(points).expect("lossless calibration");
    let medium = CtMediumBuilder::new(&ct, &grid)
        .with_model(calibration)
        .build()
        .expect("CT-derived medium");
    let baseline = HomogeneousMedium::from_minimal(1000.0, WATER_SPEED, &grid);
    let dt = 0.15 * dx / WATER_SPEED.max(layer_speed);
    let steps = (END_TIME / dt).ceil() as usize;
    let mut initial = Array3::zeros([nx, 1, 1]);
    let mut mask = Array3::from_elem([nx, 1, 1], false);
    let sensor_i = (SENSOR_X / dx).round() as usize;
    mask[[sensor_i, 0, 0]] = true;
    for i in 0..nx / 2 {
        let x = i as f64 * dx;
        initial[[i, 0, 0]] = (-0.5 * ((x - SOURCE_X) / SIGMA).powi(2)).exp();
    }
    let req = SimulationRunRequest {
        grid: &grid,
        medium: &medium,
        time_steps: steps,
        dt,
        solver_type: SolverType::FDTD,
        grid_source: GridSource {
            p0: Some(initial),
            ..GridSource::new_empty()
        },
        sensor_mask: Some(mask),
        ..leto_request(&grid, &baseline)
    };
    let result = SimulationRunner::run(&req, Vec::new()).expect("FDTD pulse propagation");
    let arrival = (INTERFACE_X - SOURCE_X) / WATER_SPEED
        + (sensor_i as f64 * dx - INTERFACE_X) / layer_speed;
    // +/- six incident Gaussian time widths. The first arrival is isolated
    // before either external boundary can return a reflected pulse.
    let half_window = 6.0 * SIGMA / WATER_SPEED;
    let mut peak = 0.0_f64;
    for n in 0..result.sensor_data.shape()[1] {
        let time = n as f64 * dt;
        let sample = result.sensor_data[[0, n]];
        assert!(sample.is_finite(), "nonfinite FDTD pressure at sample {n}");
        if (time - arrival).abs() <= half_window {
            peak = peak.max(sample.abs());
        }
    }
    assert!(peak > 0.0, "transmitted pulse missing at predicted first arrival");
    peak
}

#[test]
fn ct_air_and_bone_first_arrival_match_pressure_transmission() {
    let model = HuAcousticModel::default();
    let water = model.properties_from_hu(0.0).expect("water");
    let z_water = water.impedance().into_base();
    let mut finest = [f64::INFINITY; 2];
    // Compare to a homogeneous run with the same discretization and source
    // to remove the half-amplitude IVP split and source normalization.
    for nx in [512, 1024] {
        let incident = transmitted_peak(nx, 0.0, WATER_SPEED);
        for (i, hu) in [-1000.0, 1500.0].into_iter().enumerate() {
            let properties = model.properties_from_hu(hu).expect("material");
            let z = properties.impedance().into_base();
            let pressure_ratio = transmitted_peak(nx, hu, properties.sound_speed.into_base())
                / incident;
            let measured = pressure_ratio.powi(2) * z_water / z;
            let expected = 4.0 * z_water * z / (z_water + z).powi(2);
            finest[i] = (measured - expected).abs() / expected;
            assert!(
                measured.is_finite() && measured > 0.0,
                "nx={nx}, HU={hu}, T={measured}"
            );
            // Quantitative gate applies at the finer resolution. Do not
            // relax this tolerance to hide a failed high-contrast solver.
            if nx == 1024 {
                assert!(
                    finest[i] < 0.05,
                    "nx={nx}, HU={hu}, T={measured}, oracle={expected}, relative={}",
                    finest[i]
                );
            }
        }
    }
}
