use super::*;
use crate::heterogeneous::rasterizer::RasterLayer;
use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
use kwavers_core::constants::fundamental::{
    DENSITY_WATER_NOMINAL, SOUND_SPEED_TISSUE, SOUND_SPEED_WATER_SIM,
};
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::tissue_acoustics::DENSITY_BLOOD;
use kwavers_core::test_support::assert_rejects;
use kwavers_grid::Grid;
use leto::{Array2, Array3};

#[test]
fn test_from_arrays_basic() {
    let c = Array3::from_elem([10, 10, 10], SOUND_SPEED_WATER_SIM);
    let rho = Array3::from_elem([10, 10, 10], DENSITY_WATER_NOMINAL);

    let medium = HeterogeneousFactory::from_arrays(c, rho, None, None, None, MHZ_TO_HZ).unwrap();

    assert_eq!(medium.sound_speed[[0, 0, 0]], SOUND_SPEED_WATER_SIM);
    assert_eq!(medium.density[[0, 0, 0]], DENSITY_WATER_NOMINAL);
    assert_eq!(medium.reference_frequency.into_base(), MHZ_TO_HZ);
    assert_eq!(medium.alpha_power.get([0, 0, 0]).into_base(), 1.0);
}

#[test]
fn test_from_arrays_with_optional() {
    let c = Array3::from_elem([10, 10, 10], SOUND_SPEED_WATER_SIM);
    let rho = Array3::from_elem([10, 10, 10], DENSITY_WATER_NOMINAL);
    let alpha = Array3::from_elem([10, 10, 10], 0.5);
    let yexp = Array3::from_elem([10, 10, 10], 1.5_f64);
    let ba = Array3::from_elem([10, 10, 10], 6.0);

    let medium =
        HeterogeneousFactory::from_arrays(c, rho, Some(alpha), Some(yexp), Some(ba), MHZ_TO_HZ)
            .unwrap();

    // Caller passes the dB α₀ prefactor; storage is Np/m.
    assert_eq!(
        medium.absorption.get([0, 0, 0]).into_base(),
        0.5 * DB_TO_NP * 100.0
    );
    assert_eq!(medium.alpha_power.get([0, 0, 0]).into_base(), 1.5);
    assert_eq!(medium.nonlinearity[[0, 0, 0]], 6.0);
}

#[test]
fn test_from_functions() {
    let grid = Grid::new(10, 10, 10, 0.001, 0.001, 0.001).unwrap();

    let medium = HeterogeneousFactory::from_functions(
        &grid,
        |_x, _y, _z| SOUND_SPEED_WATER_SIM,
        |_x, _y, _z| DENSITY_WATER_NOMINAL,
        Some(Box::new(|_x, _y, z| if z > 0.005 { 0.5 } else { 0.0 })),
        Some(Box::new(|_x, _y, _z| 1.5)),
        None,
        MHZ_TO_HZ,
    );

    assert_eq!(medium.sound_speed[[0, 0, 0]], SOUND_SPEED_WATER_SIM);
    assert_eq!(medium.density[[0, 0, 0]], DENSITY_WATER_NOMINAL);
    assert_eq!(medium.alpha_power.get([0, 0, 0]).into_base(), 1.5);
}

#[test]
fn test_from_layers() {
    let grid = Grid::new(10, 10, 10, 0.001, 0.001, 0.001).unwrap();

    let layers = vec![
        (
            0.0,
            0.005,
            SOUND_SPEED_WATER_SIM,
            DENSITY_WATER_NOMINAL,
            0.0,
            0.0,
        ),
        (0.005, 0.010, SOUND_SPEED_TISSUE, DENSITY_BLOOD, 0.5, 6.0),
    ];

    let medium = HeterogeneousFactory::from_layers(&grid, &layers, MHZ_TO_HZ);

    assert_eq!(medium.sound_speed[[0, 0, 0]], SOUND_SPEED_WATER_SIM);
    assert_eq!(medium.density[[0, 0, 0]], DENSITY_WATER_NOMINAL);
    assert_eq!(medium.sound_speed[[0, 0, 9]], SOUND_SPEED_TISSUE);
    assert_eq!(medium.density[[0, 0, 9]], DENSITY_BLOOD);
}

#[test]
fn test_from_elastic_arrays_lame_inversion() {
    // Analytical verification: bone-like solid
    // c_p=3000 m/s, c_s=1500 m/s, ρ=1900 kg/m³
    // μ = 1900 * 1500² = 4.275e9 Pa
    // λ = 1900 * (3000² - 2*1500²) = 1900 * (9e6 - 4.5e6) = 8.55e9 Pa
    let n = 4usize;
    let cp = Array3::from_elem([n, n, n], 3000.0_f64);
    let cs = Array3::from_elem([n, n, n], SOUND_SPEED_WATER_SIM);
    let rho = Array3::from_elem([n, n, n], 1900.0_f64);

    let med =
        HeterogeneousFactory::from_elastic_arrays(cp.view(), cs.view(), rho.view(), MHZ_TO_HZ)
            .unwrap();

    let mu_expected = 1900.0 * SOUND_SPEED_WATER_SIM.powi(2);
    let lambda_expected = 1900.0 * (3000.0_f64.powi(2) - 2.0 * SOUND_SPEED_WATER_SIM.powi(2));
    assert!(
        (med.lame_mu[[0, 0, 0]] - mu_expected).abs() < 1.0,
        "μ={} expected={}",
        med.lame_mu[[0, 0, 0]],
        mu_expected
    );
    assert!(
        (med.lame_lambda[[0, 0, 0]] - lambda_expected).abs() < 1.0,
        "λ={} expected={}",
        med.lame_lambda[[0, 0, 0]],
        lambda_expected
    );
    assert_eq!(med.sound_speed[[0, 0, 0]], 3000.0);
    assert_eq!(med.shear_sound_speed[[0, 0, 0]], SOUND_SPEED_WATER_SIM);
}

#[test]
fn test_from_elastic_arrays_fluid_voxel() {
    // c_s = 0 → fluid: μ = 0, λ = ρ·c_p²
    let n = 2usize;
    let cp = Array3::from_elem([n, n, n], SOUND_SPEED_WATER_SIM);
    let cs = Array3::zeros([n, n, n]);
    let rho = Array3::from_elem([n, n, n], DENSITY_WATER_NOMINAL);

    let med =
        HeterogeneousFactory::from_elastic_arrays(cp.view(), cs.view(), rho.view(), MHZ_TO_HZ)
            .unwrap();

    assert_eq!(med.lame_mu[[0, 0, 0]], 0.0);
    assert!(
        (med.lame_lambda[[0, 0, 0]] - DENSITY_WATER_NOMINAL * SOUND_SPEED_WATER_SIM.powi(2)).abs()
            < 1.0
    );
}

#[test]
fn test_from_elastic_arrays_stability_violation() {
    // c_s > c_p/sqrt(2) → λ < 0, invalid
    let n = 2usize;
    let cp = Array3::from_elem([n, n, n], 1000.0_f64);
    let cs = Array3::from_elem([n, n, n], 900.0_f64);
    let rho = Array3::from_elem([n, n, n], DENSITY_WATER_NOMINAL);

    let result =
        HeterogeneousFactory::from_elastic_arrays(cp.view(), cs.view(), rho.view(), MHZ_TO_HZ);
    // c_s = 900 against c_p = 1000 violates 2*c_s^2 <= c_p^2; the message
    // names the voxel and both speeds, so a shape or density rejection cannot
    // satisfy this test.
    assert_rejects(result, "Stability violated at voxel");
}

fn plate_material() -> RasterMaterial {
    RasterMaterial {
        layer: RasterLayer {
            sound_speed: 1500.0,
            density: 1000.0,
            alpha0: 0.5,
            alpha_power: 1.5,
            nonlinearity: 3.0,
        },
        background: RasterLayer {
            sound_speed: 1000.0,
            density: 500.0,
            alpha0: 0.0,
            alpha_power: 1.0,
            nonlinearity: 0.0,
        },
        frequency_hz: 1.0e6,
    }
}

#[test]
fn test_from_height_map_matches_rasterized_plate() {
    // dx = 50 um: column 0 (h = 0) is all background, column 1
    // (h = 0.1 mm) fills k < 2 with layer material.
    let dx = 0.00005;
    let h = Array2::from_shape_vec([2, 1], vec![0.0, 0.0001]).expect("two-column map");
    let (medium, report) =
        HeterogeneousFactory::from_height_map(&h, dx, 4, 0.0, &plate_material()).unwrap();

    assert_eq!(medium.sound_speed[[0, 0, 0]], 1000.0);
    assert_eq!(medium.sound_speed[[1, 0, 0]], 1500.0);
    assert_eq!(medium.sound_speed[[1, 0, 1]], 1500.0);
    assert_eq!(medium.sound_speed[[1, 0, 2]], 1000.0);
    assert_eq!(medium.density[[1, 0, 0]], 1000.0);
    assert_eq!(medium.density[[0, 0, 3]], 500.0);
    assert_eq!(medium.alpha_power.get([1, 0, 0]).into_base(), 1.5);
    assert_eq!(medium.nonlinearity[[1, 0, 0]], 3.0);
    // Absorption round-trips Np/m -> dB -> Np/m through the single-owner
    // conversion pair, so recomputing through the same pair is bit-identical.
    let expected_np =
        reference_loss_from_decibels_per_centimetre(np_m_to_power_law_db_cm(0.5, MHZ_TO_HZ, 1.5))
            .into_base();
    assert_eq!(medium.absorption.get([1, 0, 0]).into_base(), expected_np);
    assert_eq!(medium.absorption.get([0, 0, 0]).into_base(), 0.0);
    // Column 1 lands exactly on the grid: 0.1 mm is 2 cells, no error.
    assert_eq!(report.max_length, 0.0);
}

#[test]
fn test_from_height_map_all_background_is_exact() {
    let h = Array2::from_elem((2, 2), 0.0);
    let (medium, report) =
        HeterogeneousFactory::from_height_map(&h, 0.00005, 4, 0.0, &plate_material()).unwrap();

    assert_eq!(medium.sound_speed[[1, 1, 3]], 1000.0);
    assert_eq!(medium.density[[0, 0, 0]], 500.0);
    assert_eq!(report.max_length, 0.0);
    assert_eq!(report.max_phase, 0.0);
}

#[test]
fn test_from_height_map_clamps_tall_columns_to_the_grid() {
    // Nominal 1 m on a 4-cell, 50 um grid: the whole column is layer and
    // the error is the clamped remainder.
    let dx = 0.00005;
    let h = Array2::from_elem((1, 1), 1.0);
    let (medium, report) =
        HeterogeneousFactory::from_height_map(&h, dx, 4, 0.0, &plate_material()).unwrap();

    assert_eq!(medium.sound_speed[[0, 0, 3]], 1500.0);
    assert_eq!(report.max_length, ((4.0 * dx) - 1.0).abs());
}

#[test]
fn test_from_height_map_rejects_empty_map() {
    let h = Array2::from_shape_vec([0, 2], vec![]).expect("empty map storage");
    let error =
        HeterogeneousFactory::from_height_map(&h, 0.00005, 4, 0.0, &plate_material()).unwrap_err();
    assert_eq!(
        error,
        "Invalid input: rasterize_height_map: height map must contain at least one column, got 0x2"
    );
}
