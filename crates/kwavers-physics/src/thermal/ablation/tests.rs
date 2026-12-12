use super::field::AblationField;
use super::kinetics::AblationKinetics;
use super::state::AblationState;
use aequitas::systems::si::quantities::{ThermodynamicTemperature, Time};
use asclepius::DamageIntegral;
use kwavers_core::constants::thermodynamic::{BODY_TEMPERATURE_C, KELVIN_OFFSET_C};
use leto::Array3;

#[test]
fn test_kinetics_creation() {
    let kinetics = AblationKinetics::protein_denaturation();
    assert!(kinetics.frequency_factor().into_base() > 0.0);
    assert!(kinetics.activation_energy().into_base() > 0.0);
    assert_eq!(kinetics.damage_threshold().get(), 1.0);
}

#[test]
fn test_damage_rate_temperature_dependence() {
    let kinetics = AblationKinetics::hifu_ablation();

    // Higher temperature should give higher damage rate
    let rate_43c = kinetics
        .damage_rate(ThermodynamicTemperature::from_base(KELVIN_OFFSET_C + 43.0))
        .unwrap()
        .into_base();
    let rate_50c = kinetics
        .damage_rate(ThermodynamicTemperature::from_base(KELVIN_OFFSET_C + 50.0))
        .unwrap()
        .into_base();
    let rate_70c = kinetics
        .damage_rate(ThermodynamicTemperature::from_base(KELVIN_OFFSET_C + 70.0))
        .unwrap()
        .into_base();

    assert!(rate_43c > 0.0);
    assert!(rate_50c > rate_43c); // 50°C > 43°C
    assert!(rate_70c > rate_50c); // 70°C > 50°C
}

#[test]
fn damage_increment_matches_rate_times_step() {
    let kinetics = AblationKinetics::hifu_ablation();
    let temperature = ThermodynamicTemperature::from_base(KELVIN_OFFSET_C + 60.0);
    let rate = kinetics.damage_rate(temperature).unwrap().into_base();
    let increment = kinetics
        .damage_increment(temperature, Time::from_base(0.25))
        .unwrap()
        .get();
    let rounding = 8.0 * f64::EPSILON * increment.abs().max(f64::MIN_POSITIVE);
    assert!((increment - rate * 0.25).abs() <= rounding);
}

#[test]
fn test_viability_from_damage() {
    // No damage
    assert_eq!(
        AblationKinetics::viability(DamageIntegral::zero()).get(),
        1.0
    );

    // Ω = 1 (63.2% damage) -> e^(-1)
    let unit = DamageIntegral::new(1.0).unwrap();
    assert!((AblationKinetics::viability(unit).get() - (-1.0_f64).exp()).abs() < 1e-12);

    // Ω = 5 (99.3% damage) -> e^(-5)
    let five = DamageIntegral::new(5.0).unwrap();
    assert!((AblationKinetics::viability(five).get() - (-5.0_f64).exp()).abs() < 1e-12);
}

#[test]
fn test_ablation_threshold() {
    let kinetics = AblationKinetics::hifu_ablation();

    // Below threshold
    assert!(!kinetics.is_ablated(DamageIntegral::new(0.5).unwrap()));
    assert!(!kinetics.is_ablated(DamageIntegral::new(0.99).unwrap()));

    // At threshold
    assert!(kinetics.is_ablated(DamageIntegral::new(1.0).unwrap()));

    // Above threshold
    assert!(kinetics.is_ablated(DamageIntegral::new(1.5).unwrap()));
    assert!(kinetics.is_ablated(DamageIntegral::new(10.0).unwrap()));
}

#[test]
fn test_ablation_state_update() {
    let kinetics = AblationKinetics::hifu_ablation();
    let mut state = AblationState::new(BODY_TEMPERATURE_C, &kinetics);

    // No damage at body temperature
    state.update(BODY_TEMPERATURE_C, &kinetics, 1.0).unwrap();
    assert_eq!(state.damage, 0.0);
    assert!(!state.ablated);

    // Damage accumulates at higher temperature
    state.update(60.0, &kinetics, 1.0).unwrap();
    assert!(state.damage > 0.0);
    assert!(state.viability < 1.0);

    // Continuous heating
    for _ in 0..10 {
        state.update(65.0, &kinetics, 1.0).unwrap();
    }
    assert!(state.ablated || state.damage > 0.0);
}

#[test]
fn test_kinetics_variants() {
    let protein = AblationKinetics::protein_denaturation();
    let collagen = AblationKinetics::collagen_denaturation();
    let hifu = AblationKinetics::hifu_ablation();

    // Different kinetics should give different damage rates at same temperature
    let temperature = ThermodynamicTemperature::from_base(KELVIN_OFFSET_C + 60.0);
    let rate_protein = protein.damage_rate(temperature).unwrap().into_base();
    let rate_collagen = collagen.damage_rate(temperature).unwrap().into_base();
    let rate_hifu = hifu.damage_rate(temperature).unwrap().into_base();

    // HIFU should be most aggressive
    assert!(rate_hifu > rate_protein || rate_hifu > rate_collagen);
}

#[test]
fn test_ablation_field() {
    let kinetics = AblationKinetics::hifu_ablation();
    let mut field = AblationField::new([10, 10, 10], kinetics);

    // Create temperature field
    let mut temperature = Array3::from_elem([10, 10, 10], BODY_TEMPERATURE_C);
    temperature[[5, 5, 5]] = 70.0; // Hot spot at center

    // Update multiple times
    for _ in 0..5 {
        field.update(&temperature, 0.1).unwrap();
    }

    // Center should have damage
    assert!(field.damage()[[5, 5, 5]] > 0.0);
    assert!(field.viability()[[5, 5, 5]] < 1.0);

    // Periphery should be unaffected
    assert_eq!(field.damage()[[0, 0, 0]], 0.0);
    assert_eq!(field.viability()[[0, 0, 0]], 1.0);
}

#[test]
fn test_ablation_volume_counting() {
    let kinetics = AblationKinetics::default();
    let mut field = AblationField::new([5, 5, 5], kinetics);

    // Create hotly heated field
    let mut temperature = Array3::from_elem([5, 5, 5], BODY_TEMPERATURE_C);
    for i in 1..4 {
        for j in 1..4 {
            for k in 1..4 {
                temperature[[i, j, k]] = 75.0;
            }
        }
    }

    // Update until some tissue is ablated
    for _ in 0..20 {
        field.update(&temperature, 0.1).unwrap();
    }

    // Should have some ablated volume
    let ablated_vol = field.ablated_volume();
    assert!(ablated_vol > 0, "Expected ablated volume > 0");
}

#[test]
fn invalid_field_observation_preserves_damage() {
    let mut field = AblationField::new([2, 1, 1], AblationKinetics::hifu_ablation());
    let heated = Array3::from_elem([2, 1, 1], 70.0);
    field.update(&heated, 0.1).unwrap();
    let before = field.damage().clone();

    let mut invalid = heated;
    invalid[[1, 0, 0]] = f64::NAN;
    assert!(field.update(&invalid, 0.1).is_err());
    assert_eq!(field.damage(), &before);
}

#[test]
fn ablation_preserves_recoverable_binary64_rate() {
    // Synthetic range stress. Decimal(90) reference at R = 8.314462618.
    let law = AblationKinetics::new(1e308, 2_215_970.576_949_36, 1.0, 50.0).unwrap();
    let t = ThermodynamicTemperature::from_base(333.15);
    let rate = law.damage_rate(t).unwrap().into_base();
    let reference = 3.667_874_584_177_794e-40;
    assert!((rate / reference - 1.0).abs() < 2e-13);
    let damage = law.damage_increment(t, Time::from_base(0.25)).unwrap();
    assert!((damage.get() / (0.25 * reference) - 1.0).abs() < 2e-13);
}
