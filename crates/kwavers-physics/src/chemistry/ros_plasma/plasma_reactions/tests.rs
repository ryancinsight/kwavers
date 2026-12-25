use super::chemistry::PlasmaChemistry;
use super::reaction::{zeldovich_no_rate, PlasmaReaction};
use eunomia::assert_relative_eq;
use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;

#[test]
fn test_plasma_reaction_rate() {
    // Ground truth analytical derivation:
    // k = A * exp(-E_a / (R * T))
    // Given A = 1e10, E_a = 100,000 J/mol, R = 8.314462618 J/mol/K (CODATA)
    // At T = 300K: k ≈ 1e10 * exp(-100000 / (8.314462618 * 300)) ≈ 3.87966e-8
    // At T = 1000K: k ≈ 1e10 * exp(-100000 / (8.314462618 * 1000)) ≈ 59791.3

    let reaction = PlasmaReaction {
        name: "Test".to_string(),
        reactants: vec![("A".to_string(), 1.0)],
        products: vec![("B".to_string(), 1.0)],
        activation_energy: 100e3, // 100 kJ/mol
        pre_exponential: 1e10,
        temperature_exponent: 0.0,
    };

    let k_300 = reaction.rate_constant(300.0);
    let k_1000 = reaction.rate_constant(1000.0);

    // Assert against CODATA-derived values (R = 8.314462618)
    assert_relative_eq!(k_300, 3.8796566557e-8, epsilon = 1e-12);
    assert_relative_eq!(k_1000, 5.9791298866e4, epsilon = 1e-1);
}

#[test]
fn test_plasma_chemistry() {
    let mut plasma = PlasmaChemistry::new(3000.0, ATMOSPHERIC_PRESSURE);

    // Initial concentrations should be set
    assert!(plasma.concentrations.get("H2O").unwrap() > &0.0);
    assert!(plasma.concentrations.get("N2").unwrap() > &0.0);

    // Update should change concentrations
    let h2o_initial = *plasma.concentrations.get("H2O").unwrap();
    plasma.update(1e-6); // 1 microsecond
    let h2o_final = *plasma.concentrations.get("H2O").unwrap();

    assert!(h2o_final < h2o_initial); // Water should dissociate
    assert!(plasma.concentrations.get("OH").unwrap() > &1e-10); // OH should form
}

#[test]
fn test_zeldovich_no() {
    let rate = zeldovich_no_rate(2000.0, 0.01, 0.04); // mol/m³
    assert!(
        rate > 1e-7 && rate < 1e-4,
        "SI Zeldovich NO rate at 2000 K should be ~6e-6 mol/(m³·s), got {rate:.3e}"
    );

    let rate_cold = zeldovich_no_rate(1000.0, 0.01, 0.04);
    assert_eq!(rate_cold, 0.0); // Too cold
}

#[test]
fn test_third_body_dissociation_scales_with_m() {
    let mut low_p = PlasmaChemistry::new(4000.0, ATMOSPHERIC_PRESSURE);
    let mut high_p = PlasmaChemistry::new(4000.0, 10.0 * ATMOSPHERIC_PRESSURE);

    // Isolate O2 + M -> 2O + M
    low_p.reactions.retain(|r| r.name == "Oxygen dissociation");
    high_p.reactions.retain(|r| r.name == "Oxygen dissociation");
    // Keep [O2] identical so any rate difference comes purely from [M].
    let o2 = *low_p.concentrations.get("O2").unwrap();
    high_p.concentrations.insert("O2".to_owned(), o2);
    let o_low_0 = *low_p.concentrations.get("O").unwrap();
    let o_high_0 = *high_p.concentrations.get("O").unwrap();

    let dt = 1e-9;
    low_p.update(dt);
    high_p.update(dt);

    let d_low = *low_p.concentrations.get("O").unwrap() - o_low_0;
    let d_high = *high_p.concentrations.get("O").unwrap() - o_high_0;
    assert!(
        d_high > 5.0 * d_low,
        "O2 + M dissociation must scale with [M]: d_high={d_high:.3e}, d_low={d_low:.3e}"
    );
}
