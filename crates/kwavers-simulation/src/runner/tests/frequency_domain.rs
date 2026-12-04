//! Analytic dispatch contracts for frequency-domain solvers.

use super::{leto_request, Grid, HomogeneousMedium, SimulationRunner, SolverType};

#[test]
fn helmholtz_rejects_missing_frequency_and_an_under_resolved_wavelength() {
    use crate::configs::HelmholtzConfig;

    let grid = Grid::new(8, 8, 8, 0.1e-3, 0.2e-3, 0.1e-3).unwrap();
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = leto_request(&grid, &medium);
    request.solver_type = SolverType::Helmholtz;

    let unset = HelmholtzConfig::default();
    for absent in [None, Some(&unset)] {
        request.helmholtz = absent;
        let error = SimulationRunner::run(&request, Vec::new()).unwrap_err();
        assert!(error
            .to_string()
            .contains("requires an explicit drive frequency"));
    }

    let under_resolved = HelmholtzConfig::default().with_frequency(2.0e6);
    request.helmholtz = Some(&under_resolved);
    let error = SimulationRunner::run(&request, Vec::new()).unwrap_err();
    assert!(error
        .to_string()
        .contains("at least 6 points per wavelength"));
}

#[test]
fn rayleigh_sommerfeld_uses_transducer_frequency_and_checks_override_sampling() {
    use crate::configs::HelmholtzConfig;
    use aequitas::systems::si::quantities::{Frequency, Velocity};
    use aequitas::systems::si::units::{Hertz, MeterPerSecond};
    use kwavers_transducer::array_2d::{TransducerArray2D, TransducerArray2DConfig};

    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let transducers = [TransducerArray2D::new(
        TransducerArray2DConfig::default(),
        Velocity::from_unit::<MeterPerSecond>(1500.0),
        Frequency::from_unit::<Hertz>(50.0e3),
    )
    .unwrap()];
    let mut request = leto_request(&grid, &medium);
    request.solver_type = SolverType::RayleighSommerfeld;
    request.transducers_for_rs = &transducers;
    let mut mask = leto::Array3::from_elem([8, 8, 8], false);
    mask[[2, 3, 4]] = true;
    request.sensor_mask = Some(mask);

    let baseline = SimulationRunner::run(&request, Vec::new()).unwrap();
    assert!(baseline.sensor_data[[0, 0]].is_finite() && baseline.sensor_data[[0, 0]] > 0.0);

    let under_resolved = HelmholtzConfig::default().with_frequency(1.0e6);
    request.helmholtz = Some(&under_resolved);
    let error = SimulationRunner::run(&request, Vec::new()).unwrap_err();
    assert!(error
        .to_string()
        .contains("at least 2 points per wavelength"));
}
