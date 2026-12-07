use super::calculator::MechanicalIndexCalculator;
use super::types::{MechanicalIndexResult, MechanicalIndexSafetyStatus, MechanicalIndexTissueType};
use aequitas::systems::si::quantities::Length;
use kwavers_core::constants::numerical::MPA_TO_PA;
use leto::Array3;

#[test]
fn test_mi_calculation_soft_tissue() {
    let mi_calc = MechanicalIndexCalculator::new(5.0, 0.5, MechanicalIndexTissueType::SoftTissue);

    // Create pressure field with 1 MPa peak negative pressure
    let mut pressure = Array3::zeros((10, 10, 10));
    pressure[[5, 5, 5]] = -MPA_TO_PA; // -1 MPa in Pascals

    let result = mi_calc.calculate(&pressure, 5.0).unwrap();

    let expected_mi = (1.0 * 10.0_f64.powf(-(0.5 * 5.0 * 5.0) / 20.0)) / 5.0_f64.sqrt();
    assert!((result.mi - expected_mi).abs() < 1e-6);
    assert_eq!(result.center_frequency_mhz, 5.0);
    assert!(result.is_safe()); // Well below 1.9 limit
}

#[test]
fn test_mi_safety_limits() {
    assert_eq!(MechanicalIndexTissueType::SoftTissue.safety_limit(), 1.9);
    assert_eq!(MechanicalIndexTissueType::Ophthalmic.safety_limit(), 0.23);
    assert_eq!(MechanicalIndexTissueType::Lung.safety_limit(), 0.7);
}

#[test]
fn test_mi_safety_status() {
    let mi_calc = MechanicalIndexCalculator::new(1.0, 0.3, MechanicalIndexTissueType::Ophthalmic);

    // Create field that exceeds ophthalmic limit (0.23)
    let mut pressure = Array3::zeros((10, 10, 10));
    pressure[[5, 5, 5]] = -0.5 * MPA_TO_PA; // -0.5 MPa

    let result = mi_calc.calculate(&pressure, 3.0).unwrap();

    // MI = 0.5 × 10^(-0.3*1*3/20) / sqrt(1.0), exceeds 0.23 limit
    assert!(result.mi > 0.23);
    assert_eq!(result.safety_status, MechanicalIndexSafetyStatus::Unsafe);
}

#[test]
fn depth_profile_uses_actual_signed_pressure_on_each_plane() {
    let mi_calc = MechanicalIndexCalculator::new(1.0, 0.3, MechanicalIndexTissueType::Brain);
    let depths = [0.0, 0.01, 0.05].map(Length::from_base);
    for axis in 0..3 {
        let mut shape = [2, 2, 2];
        shape[axis] = 3;
        let mut pressure = Array3::zeros(shape);
        let mut index = [0, 0, 0];
        index[axis] = 1;
        pressure[index] = -0.2 * MPA_TO_PA;
        index[axis] = 2;
        pressure[index] = -MPA_TO_PA;
        let results = mi_calc
            .calculate_depth_profile(&pressure, axis, &depths)
            .unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].mi, 0.0);
        assert!((results[1].mi - 0.2 * 10.0_f64.powf(-0.015)).abs() < 1e-12);
        assert!((results[2].mi - 10.0_f64.powf(-0.075)).abs() < 1e-12);
        let maximum = mi_calc.calculate_max_mi(&pressure, axis, &depths).unwrap();
        assert_eq!(maximum.focal_distance_cm, 5.0);
        assert_eq!(maximum.mi, results[2].mi);
    }
}

#[test]
fn test_cavitation_threshold() {
    assert!(MechanicalIndexTissueType::SoftTissue.cavitation_threshold() > 0.4);
    assert!(MechanicalIndexTissueType::Lung.cavitation_threshold() < 0.5); // Lower for gas-body tissue
}

#[test]
fn test_mi_report_format() {
    let result = MechanicalIndexResult {
        mi: 0.8,
        peak_rarefactional_pressure_mpa: 1.5,
        center_frequency_mhz: 3.5,
        safety_status: MechanicalIndexSafetyStatus::Safe,
        focal_distance_cm: 5.0,
        safety_limit: 1.9,
    };

    let report = result.format_report();
    assert!(report.contains("MI Value: 0.800"));
    assert!(report.contains("Safety Status: Safe"));
}

#[test]
fn maximum_can_be_shallower_than_the_largest_underated_peak() {
    let calc = MechanicalIndexCalculator::new(1.0, 0.3, MechanicalIndexTissueType::SoftTissue);
    let depths = [0.01, 0.10].map(Length::from_base);
    let pressure = Array3::from_shape_vec([2, 1, 1], vec![-0.9e6, -1.0e6]).unwrap();
    let result = calc.calculate_max_mi(&pressure, 0, &depths).unwrap();
    assert_eq!(result.focal_distance_cm, 1.0);
    assert!((result.mi - 0.9 * 10.0_f64.powf(-0.015)).abs() < 1e-12);
}

#[test]
fn depth_profile_rejects_invalid_geometry_and_nonfinite_pressure() {
    let calc = MechanicalIndexCalculator::new(1.0, 0.3, MechanicalIndexTissueType::SoftTissue);
    let mut pressure = Array3::from_elem([2, 1, 1], -MPA_TO_PA);
    let depths = [0.0, 0.01].map(Length::from_base);
    assert!(calc
        .calculate_max_mi(&pressure, 3, &depths)
        .unwrap_err()
        .to_string()
        .contains("depth_axis"));
    assert!(calc
        .calculate_max_mi(&pressure, 0, &depths[..1])
        .unwrap_err()
        .to_string()
        .contains("one physical depth"));
    let invalid = [0.01, 0.0].map(Length::from_base);
    assert!(calc
        .calculate_max_mi(&pressure, 0, &invalid)
        .unwrap_err()
        .to_string()
        .contains("strictly increasing"));
    pressure[[1, 0, 0]] = f64::NAN;
    assert!(calc
        .calculate_max_mi(&pressure, 0, &depths)
        .unwrap_err()
        .to_string()
        .contains("must be finite"));
}

#[test]
fn test_mi_rejects_nonpositive_frequency() {
    let mi_calc = MechanicalIndexCalculator::new(0.0, 0.5, MechanicalIndexTissueType::SoftTissue);
    let mut pressure = Array3::zeros((10, 10, 10));
    pressure[[5, 5, 5]] = -MPA_TO_PA;

    let error = mi_calc.calculate(&pressure, 1.0).unwrap_err();

    assert!(error.to_string().contains("center_frequency_mhz"));
}

#[test]
fn test_mi_rejects_negative_focal_distance() {
    let mi_calc = MechanicalIndexCalculator::new(3.0, 0.5, MechanicalIndexTissueType::SoftTissue);
    let mut pressure = Array3::zeros((10, 10, 10));
    pressure[[5, 5, 5]] = -MPA_TO_PA;

    let error = mi_calc.calculate(&pressure, -1.0).unwrap_err();

    assert!(error.to_string().contains("focal_distance_cm"));
}
