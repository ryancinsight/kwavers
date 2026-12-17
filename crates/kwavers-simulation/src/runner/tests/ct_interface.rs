//! Lossless normal-incidence propagation through CT-derived fluid media.
//! The first transmitted pulse is isolated from exterior boundary returns.

use super::{leto_request, SimulationRunner};
use crate::types::SimulationRunRequest;
use aequitas::systems::si::quantities::ReciprocalLength;
use kwavers_core::constants::hu_mapping::CranialHuProfile;
use kwavers_grid::Grid;
use kwavers_medium::{CtMediumBuilder, HomogeneousMedium};
use kwavers_solver::config::SolverType;
use kwavers_source::GridSource;
use leto::Array3;

const WATER_SPEED: f64 = 1500.0;
const DOMAIN_LENGTH: f64 = 0.040;
// 1280 cells of 31.25 µm. Air shortens the pulse by c_air/c_water ≈ 0.23, so
// this Gaussian still spans about 30 cells after transmission. The source is
// several widths from the left boundary and from the interface, and the
// record ends before either boundary return reaches the sensor.
const SOURCE_X: f64 = 0.013;
const INTERFACE_X: f64 = 0.0294;
const SENSOR_X: f64 = 0.03315;
const SIGMA: f64 = 0.00410;
const END_TIME: f64 = 38.5e-6;

fn transmitted_peak(nx: usize, layer_hu: f64, layer_speed: f64) -> f64 {
    let dx = DOMAIN_LENGTH / nx as f64;
    let grid = Grid::new(nx, 1, 1, dx, dx, dx).expect("one-dimensional grid");
    let interface_i = (INTERFACE_X / dx).round() as usize;
    let mut ct = Array3::zeros([nx, 1, 1]);
    for i in interface_i..nx {
        ct[[i, 0, 0]] = layer_hu;
    }
    let mut points = *CranialHuProfile::default().points();
    for point in &mut points {
        point.properties.reference_loss = ReciprocalLength::from_base(0.0);
    }
    let calibration = CranialHuProfile::new(points).expect("lossless calibration");
    let medium = CtMediumBuilder::new(&ct, &grid)
        .with_cranial_profile(calibration)
        .build()
        .expect("CT-derived medium");
    let baseline = HomogeneousMedium::from_minimal(1000.0, WATER_SPEED, &grid);
    let dt = 0.15 * dx / WATER_SPEED.max(layer_speed);
    let steps = (END_TIME / dt).ceil() as usize;
    let mut initial = Array3::zeros([nx, 1, 1]);
    let mut mask = Array3::from_elem([nx, 1, 1], false);
    let sensor_i = (SENSOR_X / dx).round() as usize;
    mask[[sensor_i, 0, 0]] = true;
    for i in 0..interface_i {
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
    let arrival =
        (INTERFACE_X - SOURCE_X) / WATER_SPEED + (sensor_i as f64 * dx - INTERFACE_X) / layer_speed;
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
    assert!(
        peak > 0.0,
        "transmitted pulse missing at predicted first arrival"
    );
    peak
}

#[test]
fn ct_air_and_bone_first_arrival_match_pressure_transmission() {
    let model = CranialHuProfile::default();
    let water = model.properties_from_hu(0.0).expect("water");
    let z_water = water.impedance().into_base();
    // Compare to a homogeneous run with the same discretization and source
    // to remove the half-amplitude IVP split and source normalization.
    for nx in [1280] {
        let incident = transmitted_peak(nx, 0.0, WATER_SPEED);
        for hu in [-1000.0, 1500.0] {
            let properties = model.properties_from_hu(hu).expect("material");
            let z = properties.impedance().into_base();
            let pressure_ratio =
                transmitted_peak(nx, hu, properties.sound_speed.into_base()) / incident;
            let measured = pressure_ratio.powi(2) * z_water / z;
            let expected = 4.0 * z_water * z / (z_water + z).powi(2);
            let relative_error = (measured - expected).abs() / expected;
            assert!(
                measured.is_finite() && measured > 0.0,
                "nx={nx}, HU={hu}, T={measured}"
            );
            // Quantitative gate at the resolved grid. Do not relax this
            // tolerance to hide a failed high-contrast solver.
            if nx == 1280 {
                assert!(
                    relative_error < 0.05,
                    "nx={nx}, HU={hu}, T={measured}, oracle={expected}, relative={relative_error}"
                );
            }
        }
    }
}
