use crate::pstd::PSTDConfig as PstdConfig;
use crate::pstd::PSTDSolver;
use crate::test_support::test_info;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use leto::{Array2, Array3};
use std::f64::consts::PI;

#[test]
fn test_driven_point_source_propagates_in_two_dimensions() {
    // Propagation smoke test only. The workspace kwave_reference_parity
    // target compares the signed driven field with an independent solver.
    test_info!("\n=== Driven 2-D Point Source Propagation ===");

    let n = 64;
    let frequency = MHZ_TO_HZ;
    let c0 = SOUND_SPEED_WATER_SIM;
    let wavelength = c0 / frequency;
    let dx = wavelength / 16.0; // 16 PPW

    let config = PstdConfig {
        dt: super::CFL_NUMBER * dx / c0,
        nt: 500,
        ..PstdConfig::default()
    };

    let grid = Grid::new(n, n, 1, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::from_minimal(DENSITY_WATER_NOMINAL, c0, &grid);

    // Create point source at center
    let source_pos = (n / 2, n / 2, 0);
    let mut source_data = kwavers_source::GridSource {
        p_mask: Some(Array3::zeros((n, n, 1))),
        ..kwavers_source::GridSource::default()
    };
    if let Some(ref mut mask) = source_data.p_mask {
        mask[[source_pos.0, source_pos.1, source_pos.2]] = 1.0;
    }

    // Create sine wave signal
    let signal = Array2::from_shape_fn((1, config.nt), |[_, t]| {
        let t_f64 = t as f64 * config.dt;
        (TWO_PI * frequency * t_f64).sin()
    });
    source_data.p_signal = Some(signal);

    let mut solver = PSTDSolver::new(config, grid.clone(), &medium, source_data).unwrap();

    // Run simulation
    for step in 0..solver.config.nt {
        solver.step_forward().unwrap();

        if step % 100 == 0 {
            let max_p = solver
                .fields
                .p
                .iter()
                .map(|&p| p.abs())
                .fold(0.0f64, f64::max);
            test_info!("Step {}: max pressure = {:.2e}", step, max_p);
        }
    }

    // Measure pressure away from the source
    let measurement_radius = 10; // cells from center
    let mut pressure_samples = Vec::new();

    for angle in 0..8 {
        let theta = angle as f64 * PI / 4.0;
        let i = (source_pos.0 as i32 + (measurement_radius as f64 * theta.cos()) as i32) as usize;
        let j = (source_pos.1 as i32 + (measurement_radius as f64 * theta.sin()) as i32) as usize;

        if i < n && j < n {
            pressure_samples.push(solver.fields.p[[i, j, 0]]);
        }
    }

    test_info!(
        "Point source: collected {} off-source pressure samples",
        (pressure_samples.len())
    );
    assert!(
        (pressure_samples.len()) >= 4,
        "Need at least four off-source pressure samples"
    );

    // Verify wave propagated (non-zero pressure at measurement points)
    assert!(pressure_samples.iter().all(|p| p.is_finite()));
    let avg_pressure =
        pressure_samples.iter().map(|p| p.abs()).sum::<f64>() / pressure_samples.len() as f64;
    test_info!(
        "Average pressure at measurement radius: {:.2e}",
        avg_pressure
    );
    assert!(
        avg_pressure > 0.0,
        "Wave did not propagate to measurement radius"
    );
}
