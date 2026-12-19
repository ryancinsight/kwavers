use super::*;
use aequitas::systems::si::units::{Centimeter, Hertz, Megahertz, Meter, Watt, WattPerSquareMeter};
use kwavers_core::constants::medical::{Milliwatt, MilliwattPerSquareCentimeter};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, MPA_TO_PA};

#[test]
fn mi_dimensional_check() {
    let mi = mechanical_index(-MPA_TO_PA, MHZ_TO_HZ);
    assert!((mi - 1.0).abs() < 1e-10);
}

#[test]
fn mi_rejects_nonpositive_frequency() {
    assert_eq!(mechanical_index(-MPA_TO_PA, 0.0), 0.0);
    assert_eq!(mechanical_index(-MPA_TO_PA, -MHZ_TO_HZ), 0.0);
}

fn mw(value: f64) -> Power {
    Power::from_unit::<Milliwatt>(value)
}

fn mhz(value: f64) -> Frequency {
    Frequency::from_unit::<Megahertz>(value)
}

fn cm(value: f64) -> Length {
    Length::from_unit::<Centimeter>(value)
}

fn assert_index(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} != {expected}");
}

#[test]
fn thermal_indices_are_nonnegative_ratios() {
    assert_index(thermal_index_soft_tissue(mw(210.0), mhz(1.0)).unwrap(), 1.0);
    assert_index(
        thermal_index_soft_tissue(
            Power::from_unit::<Watt>(0.21),
            Frequency::from_unit::<Hertz>(1_000_000.0),
        )
        .unwrap(),
        1.0,
    );
    assert_eq!(thermal_index_soft_tissue(mw(0.0), mhz(1.0)).unwrap(), 0.0);
}

#[test]
fn thermal_index_soft_tissue_scales_with_frequency() {
    // Independent reference (issue #1248): 70 mW * 3 MHz / 210 = 1.
    assert_index(thermal_index_soft_tissue(mw(70.0), mhz(3.0)).unwrap(), 1.0);
    assert_index(thermal_index_soft_tissue(mw(210.0), mhz(2.0)).unwrap(), 2.0);
    assert!(
        thermal_index_soft_tissue(mw(70.0), mhz(3.0)).unwrap()
            > thermal_index_soft_tissue(mw(70.0), mhz(1.0)).unwrap()
    );
    assert!(
        thermal_index_soft_tissue(mw(70.0), mhz(5.0)).unwrap()
            > thermal_index_soft_tissue(mw(70.0), mhz(3.0)).unwrap()
    );
}

#[test]
fn scanning_tib_uses_bounded_square_power_and_working_frequency() {
    assert_index(
        thermal_index_bone_scanning(mw(70.0), mhz(3.0)).unwrap(),
        1.0,
    );
    assert!(thermal_index_bone_scanning(mw(-1.0), mhz(3.0)).is_err());
    assert!(thermal_index_bone_scanning(mw(70.0), mhz(0.0)).is_err());
}

#[test]
fn scanning_tib_is_identical_to_scanning_tis() {
    // IEC 62359:2010+A1:2017 Eq. (25): below-surface scanning TIB is the
    // at-surface TIS value for the same bounded-square power and working
    // frequency. Pin the identity itself, not just one shared value, so a
    // future copy of the formula cannot drift from TIS unnoticed.
    // Regression for issue #1248.
    for (power_mw, f_mhz) in [(70.0, 3.0), (210.0, 1.0), (35.0, 5.0), (120.0, 2.5)] {
        assert_eq!(
            thermal_index_bone_scanning(mw(power_mw), mhz(f_mhz)).unwrap(),
            thermal_index_soft_tissue(mw(power_mw), mhz(f_mhz)).unwrap()
        );
    }
    // At (70 mW, 3 MHz) the IEC value is exactly 1.0. The retired
    // pressure-only `calculate_thermal_index` (P · α · f / 40 mW) returned
    // 5.25 at the corresponding inputs (0.07 W, 3 MHz, α = 1), so this
    // point also pins the surviving API where the removed third definition
    // disagreed with IEC.
    assert_index(
        thermal_index_bone_scanning(mw(70.0), mhz(3.0)).unwrap(),
        1.0,
    );
}

fn tib_sample(depth_cm: f64, power_mw: f64, intensity_mw_cm2: f64) -> BoneThermalDepthSample {
    BoneThermalDepthSample {
        depth: cm(depth_cm),
        derated_power: mw(power_mw),
        derated_ispta: Intensity::from_unit::<MilliwattPerSquareCentimeter>(intensity_mw_cm2),
    }
}

#[test]
fn non_scanning_tib_selects_depth_by_product_before_applying_the_cap() {
    let samples = [
        tib_sample(1.49, 1000.0, 2000.0),
        tib_sample(1.5, 4.0, 1600.0),
        tib_sample(2.0, 2.0, 2500.0),
        tib_sample(3.0, 44.0, 100.0),
    ];
    let result = thermal_index_bone_non_scanning(&samples, cm(1.0)).unwrap();
    assert_index(result.depth.in_unit::<Centimeter>(), 1.5);
    assert_index(result.index, 4.0 / 4.4);
}

#[test]
fn non_scanning_tib_can_be_limited_by_the_power_intensity_branch() {
    let samples = [tib_sample(2.0, 100.0, 25.0)];
    let result = thermal_index_bone_non_scanning(&samples, cm(1.0)).unwrap();
    assert_index(result.depth.in_unit::<Centimeter>(), 2.0);
    assert_index(result.index, 1.0);
    assert!(thermal_index_bone_non_scanning(&samples, cm(2.0)).is_err());
    assert!(thermal_index_bone_non_scanning(&[tib_sample(2.0, 100.0, f64::NAN)], cm(1.0)).is_err());
}

#[test]
fn tib_both_branches_are_invariant_to_unit_choice() {
    for (mw_value, intensity_value, watts, watts_per_m2, expected) in [
        (40.0, 250.0, 0.04, 2500.0, 2.0),
        (4.4, 2500.0, 0.0044, 25000.0, 1.0),
    ] {
        let conventional =
            thermal_index_bone_non_scanning(&[tib_sample(2.0, mw_value, intensity_value)], cm(1.0))
                .unwrap();
        let coherent = thermal_index_bone_non_scanning(
            &[BoneThermalDepthSample {
                depth: Length::from_unit::<Meter>(0.02),
                derated_power: Power::from_unit::<Watt>(watts),
                derated_ispta: Intensity::from_unit::<WattPerSquareMeter>(watts_per_m2),
            }],
            Length::from_unit::<Meter>(0.01),
        )
        .unwrap();
        assert_index(conventional.index, expected);
        assert_index(coherent.index, expected);
        assert_index(conventional.depth.into_base(), 0.02);
    }
}

#[test]
fn tib_depth_cutoff_and_tie_are_deterministic() {
    let aperture: Length = Length::from_base(0.01);
    let cutoff = aperture.into_base() * 1.5;
    let before = f64::from_bits(cutoff.to_bits() - 1);
    let sample = |depth, power, intensity| BoneThermalDepthSample {
        depth: Length::from_base(depth),
        derated_power: Power::from_base(power),
        derated_ispta: Intensity::from_base(intensity),
    };
    let samples = [
        sample(0.03, 0.04, 2500.0),
        sample(before, 100.0, 10000.0),
        sample(cutoff, 0.04, 2500.0),
    ];
    for ordered in [samples, [samples[2], samples[1], samples[0]]] {
        let result = thermal_index_bone_non_scanning(&ordered, aperture).unwrap();
        assert_eq!(result.depth.into_base(), cutoff);
        assert_index(result.index, 2.0);
    }
    assert!(thermal_index_bone_non_scanning(&samples[1..2], aperture).is_err());
    assert!(thermal_index_bone_non_scanning(&[], aperture).is_err());
}

#[test]
fn combined_tib_sums_pattern_indices_before_the_surface_comparison() {
    let scanning = [
        thermal_index_bone_scanning(mw(70.0), mhz(3.0)).unwrap(),
        thermal_index_bone_scanning(mw(35.0), mhz(3.0)).unwrap(),
    ];
    let surface_wins = thermal_index_bone_combined(&scanning, &[(0.5, 2.0), (3.0, 1.0)]).unwrap();
    let below_wins = thermal_index_bone_combined(&scanning, &[(0.5, 2.0), (1.0, 1.0)]).unwrap();
    assert_index(surface_wins, 5.0);
    assert_index(below_wins, 4.5);
    assert!(thermal_index_bone_combined(&scanning, &[(f64::NAN, 0.0)]).is_err());
}

#[test]
fn thermal_indices_reject_invalid_domains() {
    assert!(thermal_index_soft_tissue(mw(1.0), mhz(0.0)).is_err());
    assert!(thermal_index_soft_tissue(mw(-1.0), mhz(1.0)).is_err());
    assert!(thermal_index_soft_tissue(mw(f64::NAN), mhz(1.0)).is_err());
    assert!(thermal_index_soft_tissue(mw(1.0), mhz(f64::INFINITY)).is_err());
}

#[test]
fn thermal_index_cranial_matches_iec_definition() {
    assert_index(thermal_index_cranial(mw(80.0), cm(2.0)).unwrap(), 1.0);
    assert_index(thermal_index_cranial(mw(160.0), cm(2.0)).unwrap(), 2.0);
    assert_index(
        thermal_index_cranial(Power::from_base(0.08), Length::from_base(0.02)).unwrap(),
        1.0,
    );
    assert!(
        thermal_index_cranial(mw(80.0), cm(4.0)).unwrap()
            < thermal_index_cranial(mw(80.0), cm(2.0)).unwrap()
    );
    assert!(thermal_index_cranial(mw(-1.0), cm(2.0)).is_err());
    assert!(thermal_index_cranial(mw(80.0), cm(0.0)).is_err());
    assert!(thermal_index_cranial(mw(f64::NAN), cm(2.0)).is_err());
    assert!(thermal_index_cranial(mw(80.0), cm(f64::INFINITY)).is_err());
    assert_eq!(thermal_index_cranial(mw(0.0), cm(2.0)).unwrap(), 0.0);
}

#[test]
fn representable_indices_survive_overflow_of_intermediate_product() {
    let tis =
        thermal_index_soft_tissue(Power::from_base(1e308), Frequency::from_base(2.0)).unwrap();
    let expected = 1e308 * (2.0 / 210_000.0);
    assert!((tis / expected - 1.0).abs() <= 4.0 * f64::EPSILON);
    let tic = thermal_index_cranial(Power::from_base(1e308), Length::from_base(1e308)).unwrap();
    assert_index(tic, 0.25);
}

#[test]
fn closed_loop_cem43_fixture_is_seeded_and_uses_cem43_contract() {
    let fixture = closed_loop_cem43_fixture(60, 0.5, 37.0, 60.0, 42).expect("valid CEM43 fixture");
    let repeated = closed_loop_cem43_fixture(60, 0.5, 37.0, 60.0, 42).expect("valid CEM43 fixture");
    let shifted_seed =
        closed_loop_cem43_fixture(60, 0.5, 37.0, 60.0, 43).expect("valid CEM43 fixture");

    assert_eq!(fixture, repeated);
    assert_ne!(
        fixture.feedback_temperature_c,
        shifted_seed.feedback_temperature_c
    );
    assert_eq!(fixture.time_s.len(), 60);
    assert_eq!(fixture.time_s[0], 0.0);
    assert_eq!(fixture.time_s[1], 0.5);
    assert_eq!(fixture.fixed_temperature_c[0], 37.0);
    assert_eq!(fixture.fixed_temperature_c[30], 60.0);
    assert_eq!(fixture.underdrive_temperature_c[40], 56.0);

    let expected_initial = 0.25_f64.powf(43.0 - 37.0) * 0.5 / 60.0;
    let bound = 8.0 * f64::EPSILON * expected_initial;
    assert!((fixture.fixed_cem43_min[0] - expected_initial).abs() <= bound);
    for dose in [
        &fixture.fixed_cem43_min,
        &fixture.feedback_cem43_min,
        &fixture.underdrive_cem43_min,
    ] {
        assert!(dose.windows(2).all(|w| w[1] >= w[0]));
    }
}

#[test]
fn closed_loop_cem43_fixture_rejects_invalid_inputs() {
    assert!(closed_loop_cem43_fixture(0, 0.5, 37.0, 60.0, 0).is_err());
    assert!(closed_loop_cem43_fixture(60, 0.0, 37.0, 60.0, 0).is_err());
    assert!(closed_loop_cem43_fixture(60, 0.5, f64::NAN, 60.0, 0).is_err());
    assert!(closed_loop_cem43_fixture(60, 0.5, 37.0, 37.0, 0).is_err());
}

#[test]
fn fda_limits_positive() {
    assert!(fda_ispta_limit_mw_cm2() > 0.0);
    assert!(fda_isppa_limit_w_cm2() > 0.0);
}

#[test]
fn mechanical_index_field_matches_scalar() {
    let pressures = [-MPA_TO_PA, -2.0 * MPA_TO_PA, -0.5 * MPA_TO_PA];
    let f_hz = 3.0 * MHZ_TO_HZ;
    let field = mechanical_index_field(&pressures, f_hz);
    for (&pressure, &field_value) in pressures.iter().zip(&field) {
        let scalar_value = mechanical_index(pressure, f_hz);
        assert!(
            (field_value - scalar_value).abs() < 1e-12,
            "field={field_value} scalar={scalar_value}"
        );
    }
}

#[test]
fn mechanical_index_frequency_sweep_matches_scalar() {
    let pressure = -0.45 * MPA_TO_PA;
    let frequencies = [0.25 * MHZ_TO_HZ, MHZ_TO_HZ, 2.25 * MHZ_TO_HZ];
    let sweep = mechanical_index_frequency_sweep(pressure, &frequencies);

    for (&frequency, &sweep_value) in frequencies.iter().zip(&sweep) {
        let scalar_value = mechanical_index(pressure, frequency);
        assert!(
            (sweep_value - scalar_value).abs() < 1e-12,
            "sweep={sweep_value} scalar={scalar_value}"
        );
    }
    assert!(sweep[0] > sweep[1]);
    assert!(sweep[1] > sweep[2]);
}

#[test]
fn mechanical_index_cavitation_risk_at_threshold_is_half() {
    let risk = mechanical_index_cavitation_risk(&[0.7], 0.7, 18.0);
    assert!(
        (risk[0] - 0.5).abs() < 1e-12,
        "P_risk(MI_thr)={} != 0.5",
        risk[0]
    );
}

#[test]
fn mechanical_index_cavitation_risk_matches_logistic_formula() {
    let mechanical_indices = [0.2, 0.7, 1.0, 1.9];
    let threshold = 0.7_f64;
    let slope = 18.0_f64;
    let risk = mechanical_index_cavitation_risk(&mechanical_indices, threshold, slope);
    for (actual, mechanical_index) in risk.iter().zip(mechanical_indices) {
        let expected = 1.0 / (1.0 + (-(slope * (mechanical_index - threshold))).exp());
        assert!(
            (actual - expected).abs() < 1e-12,
            "P_risk({mechanical_index})={actual} != {expected}"
        );
    }
}

#[test]
fn mechanical_index_cavitation_risk_is_bounded_and_monotone() {
    let mechanical_indices: Vec<f64> = (0..=20).map(|index| f64::from(index) * 0.1).collect();
    let risk = mechanical_index_cavitation_risk(&mechanical_indices, 0.7, 18.0);
    for (index, &value) in risk.iter().enumerate() {
        assert!(
            (0.0..=1.0).contains(&value),
            "P_risk[{index}]={value} is outside [0, 1]"
        );
    }
    for index in 1..risk.len() {
        assert!(
            risk[index] >= risk[index - 1],
            "P_risk[{}]={} < P_risk[{}]={}",
            index,
            risk[index],
            index - 1,
            risk[index - 1]
        );
    }
}

#[test]
fn mechanical_index_cavitation_risk_rejects_invalid_domains() {
    assert_eq!(
        mechanical_index_cavitation_risk(&[0.7, f64::NAN], 0.7, 18.0),
        vec![0.5, 0.0]
    );
    assert_eq!(
        mechanical_index_cavitation_risk(&[0.7, 1.0], f64::NAN, 18.0),
        vec![0.0, 0.0]
    );
    assert_eq!(
        mechanical_index_cavitation_risk(&[0.7, 1.0], 0.7, 0.0),
        vec![0.0, 0.0]
    );
    assert_eq!(
        mechanical_index_cavitation_risk(&[0.7, 1.0], 0.7, f64::INFINITY),
        vec![0.0, 0.0]
    );
}
