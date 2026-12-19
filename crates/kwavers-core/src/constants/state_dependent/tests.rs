use super::*;
use crate::constants::fundamental::ATMOSPHERIC_PRESSURE;
use crate::constants::numerical::MPA_TO_PA;

#[test]
fn test_sound_speed_water_temperature_dependence() {
    let constants = StateDependentConstants::default();

    let c_20 = constants.sound_speed_water(20.0, ATMOSPHERIC_PRESSURE);
    let c_21 = constants.sound_speed_water(21.0, ATMOSPHERIC_PRESSURE);

    let dc_dt = c_21 - c_20;
    assert!(
        (dc_dt - 3.0).abs() < 1.0,
        "dc/dT should be ~3.0 m/s/K, got {}",
        dc_dt
    );

    let c_37 = constants.sound_speed_water(37.0, ATMOSPHERIC_PRESSURE);
    assert!(
        (c_37 - 1525.0).abs() < 10.0,
        "Sound speed at 37°C should be ~1525 m/s, got {}",
        c_37
    );
}

#[test]
fn test_attenuation_coefficient_tissue_uses_soft_tissue_power() {
    use crate::constants::fundamental::ACOUSTIC_ABSORPTION_TISSUE;
    use crate::constants::thermodynamic::BODY_TEMPERATURE_C;
    use crate::constants::tissue_acoustics::SOFT_TISSUE_ABSORPTION_POWER_Y;
    use crate::constants::DB_TO_NP;

    let constants = StateDependentConstants::default();

    // At the 37 °C reference temperature the Q10 factor is exactly one, so
    // the returned values are the bare power law α₀·f^y converted to Np/m.
    let a_1mhz = constants.attenuation_coefficient_tissue(1.0e6, BODY_TEMPERATURE_C);
    let expected_1mhz = ACOUSTIC_ABSORPTION_TISSUE * DB_TO_NP * 100.0;
    assert!(
        (a_1mhz - expected_1mhz).abs() < 1e-9,
        "α(1 MHz) should be {expected_1mhz} Np/m, got {a_1mhz}"
    );

    // The frequency ratio pins the exponent: with the crate's soft-tissue
    // power y = 1.1 the ratio over one octave is 2^1.1 ≈ 2.1435; the
    // previously hard-coded y = 1.5 gives 2^1.5 ≈ 2.8284 and fails here.
    let a_2mhz = constants.attenuation_coefficient_tissue(2.0e6, BODY_TEMPERATURE_C);
    let ratio_2 = a_2mhz / a_1mhz;
    let expected_ratio_2 = 2.0_f64.powf(SOFT_TISSUE_ABSORPTION_POWER_Y);
    assert!(
        (ratio_2 - expected_ratio_2).abs() < 1e-9,
        "α(2 MHz)/α(1 MHz) should be 2^{SOFT_TISSUE_ABSORPTION_POWER_Y} = {expected_ratio_2}, got {ratio_2}"
    );

    // A second, wider frequency pair pins the same exponent independently.
    let a_5mhz = constants.attenuation_coefficient_tissue(5.0e6, BODY_TEMPERATURE_C);
    let ratio_5 = a_5mhz / a_1mhz;
    let expected_ratio_5 = 5.0_f64.powf(SOFT_TISSUE_ABSORPTION_POWER_Y);
    assert!(
        (ratio_5 - expected_ratio_5).abs() < 1e-9,
        "α(5 MHz)/α(1 MHz) should be 5^{SOFT_TISSUE_ABSORPTION_POWER_Y} = {expected_ratio_5}, got {ratio_5}"
    );
}

#[test]
fn test_dynamic_viscosity_water() {
    let constants = StateDependentConstants::default();

    let eta_20 = constants.dynamic_viscosity_water(20.0);
    assert!(
        (eta_20 - 1.002e-3).abs() < 1e-5,
        "Viscosity at 20°C should be ~1.002e-3 Pa·s, got {}",
        eta_20
    );

    let eta_37 = constants.dynamic_viscosity_water(37.0);
    assert!(
        (eta_37 - 0.692e-3).abs() < 5e-5,
        "Viscosity at 37°C should be ~0.692e-3 Pa·s, got {}",
        eta_37
    );

    assert!(
        eta_20 > eta_37,
        "Viscosity should decrease with temperature"
    );
}

#[test]
fn test_surface_tension_water() {
    let constants = StateDependentConstants::default();

    let sigma_20 = constants.surface_tension_water(20.0);
    assert!(
        (sigma_20 - 0.0728).abs() < 0.005,
        "Surface tension at 20°C should be ~0.0728 N/m, got {}",
        sigma_20
    );

    let sigma_100 = constants.surface_tension_water(100.0);
    assert!(
        (sigma_100 - 0.0589).abs() < 0.01,
        "Surface tension at 100°C should be ~0.0589 N/m, got {}",
        sigma_100
    );

    assert!(
        sigma_20 > sigma_100,
        "Surface tension should decrease with temperature"
    );
}

#[test]
fn test_nonlinear_parameter() {
    let constants = StateDependentConstants::default();

    let ba_20 = constants.nonlinear_parameter_water(20.0);
    assert!(
        (ba_20 - 5.0).abs() < 0.1,
        "B/A at 20°C should be ~5.0, got {}",
        ba_20
    );

    let ba_37 = constants.nonlinear_parameter_water(37.0);
    assert!(ba_37 > ba_20, "B/A should increase with temperature");
}

#[test]
fn test_acoustic_impedance() {
    let constants = StateDependentConstants::default();

    let z_20 = constants.acoustic_impedance_water(20.0, ATMOSPHERIC_PRESSURE);
    assert!(
        (z_20 - 1.48e6).abs() < 0.05e6,
        "Acoustic impedance at 20°C should be ~1.48 MRayl, got {}",
        z_20
    );
}

#[test]
fn test_cavitation_threshold() {
    let constants = StateDependentConstants::default();

    let p_thresh = constants.cavitation_threshold(20.0, 1e-6, ATMOSPHERIC_PRESSURE);

    assert!(
        p_thresh < 0.0,
        "Cavitation threshold should be negative (tension)"
    );
    assert!(
        p_thresh.abs() < MPA_TO_PA,
        "Cavitation threshold should be reasonable magnitude"
    );
}

#[test]
fn test_cavitation_threshold_infinite_for_nonpositive_radius() {
    let constants = StateDependentConstants::default();

    // Guard: a non-positive nucleus radius has no finite threshold; the
    // sentinel is NEG_INFINITY in this function's negative-tension sign
    // convention (a tension no pressure can reach).
    assert_eq!(
        constants.cavitation_threshold(20.0, 0.0, ATMOSPHERIC_PRESSURE),
        f64::NEG_INFINITY
    );
    assert_eq!(
        constants.cavitation_threshold(20.0, -1e-6, ATMOSPHERIC_PRESSURE),
        f64::NEG_INFINITY
    );
}

#[test]
fn test_prandtl_number() {
    let constants = StateDependentConstants::default();

    let pr = constants.prandtl_number_water(20.0);
    assert!(
        (pr - 7.0).abs() < 2.0,
        "Prandtl number at 20°C should be ~7, got {}",
        pr
    );
}

#[test]
fn test_reynolds_number() {
    let constants = StateDependentConstants::default();

    let re = constants.reynolds_number_water(0.1, 0.01, 20.0);

    assert!(
        re > 500.0 && re < 2000.0,
        "Reynolds number should be in laminar regime, got {}",
        re
    );
}

#[test]
fn test_vft_viscosity_known_values() {
    let constants = StateDependentConstants::default();

    let eta_0 = constants.dynamic_viscosity_water(0.0);
    assert!(
        (eta_0 - 1.787e-3).abs() / 1.787e-3 < 0.03,
        "VFT viscosity at 0°C: expected ~1.787e-3, got {eta_0:.4e}"
    );

    let eta_20 = constants.dynamic_viscosity_water(20.0);
    assert!(
        (eta_20 - 1.002e-3).abs() / 1.002e-3 < 0.03,
        "VFT viscosity at 20°C: expected ~1.002e-3, got {eta_20:.4e}"
    );

    let eta_100 = constants.dynamic_viscosity_water(100.0);
    assert!(
        (eta_100 - 2.82e-4).abs() / 2.82e-4 < 0.03,
        "VFT viscosity at 100°C: expected ~2.82e-4, got {eta_100:.4e}"
    );

    let eta_50 = constants.dynamic_viscosity_water(50.0);
    assert!(eta_0 > eta_20, "η must decrease 0°C → 20°C");
    assert!(eta_20 > eta_50, "η must decrease 20°C → 50°C");
    assert!(eta_50 > eta_100, "η must decrease 50°C → 100°C");
}

#[test]
fn test_viscosity_arrhenius() {
    let eta = StateDependentConstants::viscosity_arrhenius(5e-5, 30_000.0, 300.0);
    let expected =
        5e-5 * (30_000.0_f64 / (crate::constants::fundamental::GAS_CONSTANT * 300.0)).exp();
    assert!(
        (eta - expected).abs() < 1e-10,
        "Arrhenius model must reproduce exact exponential, got {eta:.6e}"
    );

    let eta_hot = StateDependentConstants::viscosity_arrhenius(5e-5, 30_000.0, 500.0);
    assert!(
        eta > eta_hot,
        "Viscosity should decrease with temperature (Arrhenius)"
    );
}
