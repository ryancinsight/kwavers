use super::calculator::MechanicalIndexCalculator;
use super::types::{MechanicalIndexResult, MechanicalIndexSafetyStatus, MechanicalIndexTissueType};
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
fn test_mi_depth_profile() {
    let mi_calc = MechanicalIndexCalculator::new(3.0, 0.5, MechanicalIndexTissueType::Brain);

    let mut pressure = Array3::zeros((10, 10, 10));
    pressure[[5, 5, 5]] = -0.8 * MPA_TO_PA; // -0.8 MPa

    let depths = vec![1.0, 3.0, 5.0, 7.0];
    let results = mi_calc.calculate_depth_profile(&pressure, &depths).unwrap();

    assert_eq!(results.len(), 4);
    // MI should decrease with depth due to attenuation
    assert!(results[3].mi < results[0].mi);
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
fn test_calculate_max_mi_selects_shallowest_depth_under_attenuation() {
    // Correction note (kwavers #1312): this test originally codified the
    // defect as if it were the specification. `calculate_max_mi`
    // evaluates the derating curve of the single whole-field global
    // peak, so its maximum is trivially the un-derated z = 0 value no
    // matter where the peak actually sits in the field — for a deep
    // focus it reports the surface MI, not the in-situ MI. The
    // assertions below now document that legacy curve semantics
    // explicitly; the spatially correct worst-case assessment is
    // `calculate_max_mi_depth_resolved`, covered by
    // `test_depth_resolved_max_mi_derates_deep_focus_at_its_own_depth`.
    let mi_calc = MechanicalIndexCalculator::new(4.0, 0.5, MechanicalIndexTissueType::SoftTissue);
    let mut pressure = Array3::zeros((10, 10, 10));
    pressure[[5, 5, 5]] = -MPA_TO_PA;

    let result = mi_calc.calculate_max_mi(&pressure, 6.0, 4).unwrap();

    assert_eq!(result.focal_distance_cm, 0.0);
    assert_eq!(result.safety_status, MechanicalIndexSafetyStatus::Safe);
    assert!((result.peak_rarefactional_pressure_mpa - 1.0).abs() < 1e-12);
    assert!((result.mi - 0.5).abs() < 1e-12);
}

/// Regression for kwavers #1312: a deep focus must be assessed at its
/// derated in-situ pressure. The only rarefactional peak in this field
/// is −1 MPa in the plane at 5 cm depth; at 1 MHz with the standard
/// 0.3 dB/cm/MHz derating its MI is 10^(−0.3·1·5/20) / √1 ≈ 0.8414.
/// The pre-fix API (`calculate_max_mi` over the global peak) returns
/// the un-derated surface value 1.0 for this same field.
#[test]
fn test_depth_resolved_max_mi_derates_deep_focus_at_its_own_depth() {
    let mi_calc = MechanicalIndexCalculator::new(1.0, 0.3, MechanicalIndexTissueType::SoftTissue);

    // Depth axis 0 with 0.5 cm plane spacing: plane 10 lies at 5.0 cm.
    let mut pressure = Array3::zeros((11, 3, 3));
    pressure[[10, 1, 1]] = -MPA_TO_PA; // −1 MPa at 5 cm depth

    let result = mi_calc
        .calculate_max_mi_depth_resolved(&pressure, 0, 0.5)
        .unwrap();

    let expected_mi = 10.0_f64.powf(-(0.3 * 1.0 * 5.0) / 20.0);
    assert_eq!(result.focal_distance_cm, 5.0);
    assert!((result.mi - expected_mi).abs() < 1e-12);
    assert!((result.peak_rarefactional_pressure_mpa - expected_mi).abs() < 1e-12);
    // The derated deep-focus MI is strictly below the un-derated
    // surface value 1.0 that the global-peak calculation reports.
    assert!(result.mi < 1.0);
}

/// The depth-resolved maximum is taken over derated per-plane peaks:
/// a shallower, larger peak whose derated MI exceeds the deep focus's
/// must win, at its own depth.
#[test]
fn test_depth_resolved_max_mi_selects_largest_derated_plane() {
    let mi_calc = MechanicalIndexCalculator::new(1.0, 0.3, MechanicalIndexTissueType::SoftTissue);

    let mut pressure = Array3::zeros((11, 3, 3));
    pressure[[10, 1, 1]] = -MPA_TO_PA; // −1 MPa at 5.0 cm → MI ≈ 0.8414
    pressure[[2, 1, 1]] = -1.5 * MPA_TO_PA; // −1.5 MPa at 1.0 cm → MI ≈ 1.5·10^(−0.015) ≈ 1.449

    let result = mi_calc
        .calculate_max_mi_depth_resolved(&pressure, 0, 0.5)
        .unwrap();

    let expected_mi = 1.5 * 10.0_f64.powf(-(0.3 * 1.0 * 1.0) / 20.0);
    assert_eq!(result.focal_distance_cm, 1.0);
    assert!((result.mi - expected_mi).abs() < 1e-12);
}

#[test]
fn test_depth_resolved_max_mi_rejects_invalid_geometry() {
    let mi_calc = MechanicalIndexCalculator::new(1.0, 0.3, MechanicalIndexTissueType::SoftTissue);
    let mut pressure = Array3::zeros((4, 4, 4));
    pressure[[1, 1, 1]] = -MPA_TO_PA;

    let axis_error = mi_calc
        .calculate_max_mi_depth_resolved(&pressure, 3, 0.5)
        .unwrap_err();
    assert!(axis_error.to_string().contains("depth_axis"));

    let spacing_error = mi_calc
        .calculate_max_mi_depth_resolved(&pressure, 0, 0.0)
        .unwrap_err();
    assert!(spacing_error.to_string().contains("plane_spacing_cm"));

    let empty = Array3::zeros((4, 4, 4));
    let empty_error = mi_calc
        .calculate_max_mi_depth_resolved(&empty, 0, 0.5)
        .unwrap_err();
    assert!(empty_error.to_string().contains("pressure_field"));
}

#[test]
fn test_calculate_max_mi_rejects_single_depth_sample() {
    let mi_calc = MechanicalIndexCalculator::new(3.0, 0.5, MechanicalIndexTissueType::SoftTissue);
    let mut pressure = Array3::zeros((10, 10, 10));
    pressure[[5, 5, 5]] = -MPA_TO_PA;

    let error = mi_calc.calculate_max_mi(&pressure, 5.0, 1).unwrap_err();

    assert!(error.to_string().contains("num_points"));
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
