use aequitas::systems::si::{
    quantities::{Length, Pressure, ThermodynamicTemperature},
    units::{DegreeCelsius, Megapascal},
};
use kwavers_core::constants::{
    state_dependent::StateDependentConstants, water::if97_saturation_pressure,
};

const ATMOSPHERE_PA: f64 = 101_325.0;

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{actual} vs {expected} (tol {tolerance})"
    );
}
#[test]
fn pure_water_compression_matches_measured_pressure_dependence() {
    let model = StateDependentConstants::default();
    // NPL distilled-water pressure increments; cross-model disagreement reaches 1.004 m/s.
    for (celsius, pressure_above_atm_pa, expected_delta_m_s) in [
        (20.0, 10e6, 16.446),
        (37.0, 10e6, 17.155),
        (5.0, 3e6, 4.644),
    ] {
        let c0 = model.sound_speed_water(celsius, ATMOSPHERE_PA);
        let c1 = model.sound_speed_water(celsius, ATMOSPHERE_PA + pressure_above_atm_pa);
        assert_close(c1 - c0, expected_delta_m_s, 1.1);
    }
}
#[test]
fn sound_speed_water_pressure_coefficient_matches_tait_and_measurement() {
    let model = StateDependentConstants::default();
    // Accepted reference value at 20 °C, 1 atm: 1482.2 m/s (NPL distilled
    // water tables; Del Grosso & Mader 1972 give 1482.4 m/s; the Marczak
    // polynomial gives 1482.46 m/s). The stated ±2.5 m/s tolerance is the
    // "~1480 m/s class" band: it also covers the IF97 formulation's known
    // +1.2 m/s deviation at this state point (it returns 1483.42 m/s; its
    // own Table 5 values are pinned separately to 1e-5 in
    // `typed_if97_sound_speed_matches_published_table_five`).
    let c_ref = model.sound_speed_water(20.0, ATMOSPHERE_PA);
    assert_close(c_ref, 1482.2, 2.5);

    // Effective pressure coefficient β_eff = Δc/(c·Δp) over a 1 MPa step.
    // The crate's Tait constants (B = 3.046e8 Pa, n = 7.15) imply the
    // tangent β = (1 − 1/n)/(2(p₀ + B)) = 1.41e-9 Pa⁻¹ at atmospheric
    // pressure, and the measured NPL secant over 10 MPa is 1.11e-9 Pa⁻¹.
    // The asserted band contains both; the β = 1.0e-10 Pa⁻¹ of the
    // superseded Marczak-plus-linear-correction formula (removed with the
    // IF97 rewrite in 29b938afd) sits an order of magnitude below the band
    // and fails this test.
    let c_high = model.sound_speed_water(20.0, ATMOSPHERE_PA + 1.0e6);
    let beta_eff = (c_high - c_ref) / (c_ref * 1.0e6);
    assert!(
        (1.0e-9..=1.8e-9).contains(&beta_eff),
        "effective pressure coefficient {beta_eff:e} Pa^-1 outside [1.0e-9, 1.8e-9]"
    );
}
#[test]
fn blake_tension_matches_pressure_curve_stationary_points() {
    let model = StateDependentConstants::default();
    // Independently bisected stationary pressure at 20 C (0.07274 N/m, 2338.8 Pa).
    for (radius_m, expected_tension_pa) in [
        (0.3e-6, -269_082.42),
        (1e-6, -142_182.21),
        (10e-6, -100_990.62),
    ] {
        let tension = model.cavitation_threshold(20.0, radius_m, ATMOSPHERE_PA);
        assert_close(tension, expected_tension_pa, 100.0);
    }
}
#[test]
fn typed_if97_sound_speed_matches_published_table_five() {
    let model = StateDependentConstants::new(10.0, 6.0e6);
    // IAPWS R7-97(2012), Table 5. Pressure remains absolute with a custom reference state.
    for (kelvin, mpa, expected_m_s) in [
        (300.0, 3.0, 1_507.739_21),
        (300.0, 80.0, 1_634.690_54),
        (500.0, 3.0, 1_240.713_37),
    ] {
        let speed = model
            .sound_speed_water_typed(
                ThermodynamicTemperature::from_base(kelvin),
                Pressure::from_unit::<Megapascal>(mpa),
            )
            .unwrap()
            .into_base();
        assert_close(speed, expected_m_s, 1e-5);
    }
}
#[test]
fn typed_units_and_phase_boundary_are_explicit() {
    let model = StateDependentConstants::default();
    let temperature = ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(20.0);
    let atmosphere = Pressure::from_base(ATMOSPHERE_PA);
    let speed = model
        .sound_speed_water_typed(temperature, atmosphere)
        .unwrap()
        .into_base();
    let tension = |r| {
        model
            .cavitation_threshold_typed(temperature, Length::from_base(r), atmosphere)
            .into_base()
    };
    assert_eq!(speed, model.sound_speed_water(20.0, ATMOSPHERE_PA));
    assert_eq!(
        tension(1e-6),
        model.cavitation_threshold(20.0, 1e-6, ATMOSPHERE_PA)
    );
    assert_eq!(tension(f64::NAN), f64::NEG_INFINITY);
    let warm = ThermodynamicTemperature::from_base(500.0);
    let saturation = if97_saturation_pressure(warm);
    assert_close(saturation.in_unit::<Megapascal>(), 2.638_897_76, 1e-8);
    let at_pressure = |pressure| model.sound_speed_water_typed(warm, pressure);
    assert!(at_pressure(saturation).is_some());
    assert!(at_pressure(saturation - Pressure::from_base(1.0)).is_none());
    assert!(at_pressure(Pressure::from_base(f64::NAN)).is_none());
    assert!(model.sound_speed_water(20.0, 0.0).is_nan());
}
