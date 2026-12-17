use crate::forward::pstd::config::{PSTDConfig, PowerLawDispersion};
use crate::forward::pstd::PSTDSolver;
use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::absorption::power_law::power_law_db_cm_to_np_omega_m;
use kwavers_medium::HomogeneousMedium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_source::GridSource;
use std::f64::consts::TAU;

/// The heat-source absorption scales `α_SI` by `ω^y` with the exponent the
/// kernel resolved, here the medium's `y = 1`, not the configured 1.5.
#[test]
fn absorption_at_frequency_uses_the_resolved_exponent() {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    medium.set_acoustic_properties(0.7, 1.0, 5.0).unwrap();
    let config = PSTDConfig {
        nt: 2,
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.5,
        },
        power_law_dispersion: PowerLawDispersion::Omitted,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
    let omega = TAU * 2.0e6;
    solver.populate_alpha_np_m_at_frequency(omega);
    // ω¹ is exact, so α(ω) = α_SI · ω holds bit for bit.
    let expected = power_law_db_cm_to_np_omega_m(0.7, 1.0) * omega;
    let alpha = solver.alpha_np_m().unwrap();
    assert!(alpha.iter().all(|&value| value == expected));
}

/// With a per-voxel exponent each voxel scales by its own `ω^y(r)`.
#[test]
fn absorption_at_frequency_scales_each_voxel_by_its_exponent() {
    use kwavers_medium::heterogeneous::HeterogeneousMedium;

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let background = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let mut medium = HeterogeneousMedium::from_homogeneous(&background, &grid).unwrap();
    medium.use_trilinear_interpolation = false;
    // Np/m storage (storage convention in `kwavers_medium::core`): the 0.7
    // dB/cm prefactor converted once, so `alpha_coefficient` keeps reporting
    // the same SI values and the expectations below are unchanged.
    medium.absorption.fill(
        aequitas::systems::si::quantities::ReciprocalLength::from_base(0.7 * DB_TO_NP * 100.0),
    );

    let exponent_at = |i: usize| if i < 4 { 1.3 } else { 1.7 };
    let exponents =
        leto::Array3::from_shape_fn([grid.nx, grid.ny, grid.nz], |[i, _, _]| exponent_at(i));
    medium.alpha_power = kwavers_medium::heterogeneous::AbsorptionField::from_base(exponents);
    let config = PSTDConfig {
        nt: 2,
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.3,
        },
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
    assert!(matches!(
        solver.absorption.as_ref().unwrap().spectrum,
        crate::forward::pstd::physics::absorption::ExponentSpectrum::Stratified(_)
    ));
    let omega = TAU * 2.0e6;
    solver.populate_alpha_np_m_at_frequency(omega);
    // α_SI and ω^y are formed by the same operations as in the solver, so each
    // voxel matches bit for bit; a configured-exponent scaling would put
    // ω^1.3 on the y = 1.7 half.
    let alpha = solver.alpha_np_m().unwrap();
    for ([i, _, _], &value) in alpha.indexed_iter() {
        let y = exponent_at(i);
        assert_eq!(value, power_law_db_cm_to_np_omega_m(0.7, y) * omega.powf(y));
    }
}

/// A skull voxel with φ = 0.28 deposits 0.28 times the heat of a φ = 1 voxel
/// when the acoustic fields match. Propagation attenuation is not rewritten.
#[test]
fn pstd_heat_source_scales_with_the_voxel_absorption_fraction() {
    use kwavers_medium::heterogeneous::HeterogeneousMedium;

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let mut background = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    background.set_acoustic_properties(0.7, 1.0, 5.0).unwrap();
    let mut medium = HeterogeneousMedium::from_homogeneous(&background, &grid).unwrap();
    medium.set_absorption_fraction_at([4, 0, 0], 0.28).unwrap();
    assert!(medium.set_absorption_fraction_at([4, 0, 0], 1.5).is_err());
    assert_eq!(medium.absorption_fraction_at([4, 0, 0]), 0.28);

    let config = PSTDConfig {
        nt: 2,
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.5,
        },
        power_law_dispersion: PowerLawDispersion::Omitted,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
    let omega = TAU * 1.0e6;
    solver.populate_alpha_np_m_at_frequency(omega);
    solver.fields.p[[0, 0, 0]] = 1.0e5;
    solver.fields.p[[4, 0, 0]] = 1.0e5;
    let heat = solver.compute_acoustic_heat_source();
    let full = heat[[0, 0, 0]];
    let partial = heat[[4, 0, 0]];
    assert!(full.abs() > 0.0, "the reference voxel must deposit heat");
    assert!(
        (partial / full - 0.28).abs() < 1e-12,
        "φ = 0.28 heat {partial} vs φ = 1 heat {full}"
    );
    let alpha = solver.alpha_np_m().unwrap();
    assert!((alpha[[4, 0, 0]] / alpha[[0, 0, 0]] - 0.28).abs() < 1e-12);
}
