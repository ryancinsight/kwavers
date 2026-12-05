//! Unit tests for `ConservationChecker` and associated types.

use std::collections::HashMap;

use leto::Array3;

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;

use crate::conservation::detectors::ConservationViolationDetector;

use super::checker::ConservationChecker;
use super::types::{AnalysisConservationLaw, ConservationResult};

#[test]
fn test_conservation_checker_creation() -> KwaversResult<()> {
    let grid = Grid::new(16, 16, 16, 0.1, 0.1, 0.1)?;
    let checker = ConservationChecker::new(grid, 1e-6);

    assert_eq!(checker.check_count, 0);

    Ok(())
}

#[test]
fn test_conservation_law_display() {
    assert_eq!(AnalysisConservationLaw::Mass.to_string(), "Mass");
    assert_eq!(AnalysisConservationLaw::Momentum.to_string(), "Momentum");
    assert_eq!(AnalysisConservationLaw::Energy.to_string(), "Energy");
    assert_eq!(AnalysisConservationLaw::Charge.to_string(), "Charge");
}

#[test]
fn test_initialization() -> KwaversResult<()> {
    let grid = Grid::new(8, 8, 8, 0.1, 0.1, 0.1)?;
    let mut checker = ConservationChecker::new(grid, 1e-6);

    let mut fields = HashMap::new();
    fields.insert("pressure".to_string(), Array3::ones((8, 8, 8)));

    let result = checker.initialize(&fields, &["pressure"])?;
    assert_eq!(result.len(), 1);
    assert!(result.contains_key("pressure"));

    Ok(())
}

#[test]
fn test_perfect_conservation() -> KwaversResult<()> {
    let grid = Grid::new(8, 8, 8, 0.1, 0.1, 0.1)?;
    let mut checker = ConservationChecker::new(grid, 1e-10);

    let mut fields = HashMap::new();
    let pressure = Array3::ones((8, 8, 8));
    fields.insert("pressure".to_string(), pressure.clone());

    checker.initialize(&fields, &["pressure"])?;

    let results = checker.check(&fields, 0.0)?;
    let pressure_result = results.get("pressure").unwrap();

    assert_eq!(pressure_result.relative_error, 0.0);
    assert!(pressure_result.passed);

    Ok(())
}

#[test]
fn test_conservation_violation_detection() -> KwaversResult<()> {
    let grid = Grid::new(8, 8, 8, 0.1, 0.1, 0.1)?;
    let mut checker = ConservationChecker::new(grid, 1e-10);

    let mut fields = HashMap::new();
    fields.insert("pressure".to_string(), Array3::ones((8, 8, 8)));

    checker.initialize(&fields, &["pressure"])?;

    let mut pressure_modified = Array3::ones((8, 8, 8));
    pressure_modified[[0, 0, 0]] = 1.5;
    fields.insert("pressure".to_string(), pressure_modified);

    let results = checker.check(&fields, 0.0)?;
    let pressure_result = results.get("pressure").unwrap();

    assert!(pressure_result.relative_error > 0.0);
    assert!(!pressure_result.passed);
    let msg = pressure_result
        .error_message
        .as_deref()
        .expect("error_message must be Some when check fails");
    assert!(
        !msg.is_empty(),
        "error_message must be non-empty when check fails"
    );

    Ok(())
}

#[test]
fn test_infer_law_from_name() -> KwaversResult<()> {
    assert_eq!(
        ConservationChecker::infer_law_from_name("pressure"),
        AnalysisConservationLaw::Charge
    );
    assert_eq!(
        ConservationChecker::infer_law_from_name("density"),
        AnalysisConservationLaw::Mass
    );
    assert_eq!(
        ConservationChecker::infer_law_from_name("velocity_x"),
        AnalysisConservationLaw::Momentum
    );
    assert_eq!(
        ConservationChecker::infer_law_from_name("thermal_energy"),
        AnalysisConservationLaw::Energy
    );

    Ok(())
}

fn charge_values(values: &[f64]) -> HashMap<String, Array3<f64>> {
    let field = Array3::from_shape_vec((values.len(), 1, 1), values.to_vec()).unwrap();
    HashMap::from([("charge".to_string(), field)])
}

fn check_charge(
    initial: &[f64],
    current: &[f64],
    spacing: f64,
    tolerance: f64,
) -> KwaversResult<ConservationResult> {
    let mut checker = ConservationChecker::new(
        Grid::new(initial.len(), 1, 1, spacing, spacing, spacing)?,
        tolerance,
    );
    checker.initialize(&charge_values(initial), &["charge"])?;
    Ok(checker
        .check(&charge_values(current), 1.0)?
        .remove("charge")
        .unwrap())
}

#[test]
fn normalization_is_invariant_to_cell_volume_and_field_units() -> KwaversResult<()> {
    for (spacing, scale) in [
        (0.5, 1.0),
        (0.25, 2.0_f64.powi(-330)),
        (0.125, 2.0_f64.powi(330)),
    ] {
        let balanced = [scale, -scale, 0.0];
        let small = check_charge(&balanced, &[scale, -scale, scale / 8.0], spacing, 0.125)?;
        let large = check_charge(&balanced, &[scale, -scale, scale / 2.0], spacing, 0.125)?;
        let resolved = check_charge(
            &[4.0 * scale, -3.0 * scale],
            &[5.0 * scale, -3.0 * scale],
            spacing,
            0.5,
        )?;
        assert_eq!((small.relative_error, small.passed), (0.0625, true));
        assert_eq!((large.relative_error, large.passed), (0.25, false));
        assert_eq!(large.absolute_change, scale * 0.5 * spacing.powi(3));
        assert_eq!((resolved.relative_error, resolved.passed), (1.0, false));
    }
    let nearly_balanced = check_charge(
        &[1.0, -1.0 + f64::EPSILON],
        &[1.125, -1.0 + f64::EPSILON],
        1.0,
        0.01,
    )?;
    assert!((nearly_balanced.relative_error - 0.0625).abs() < f64::EPSILON);
    assert!(!nearly_balanced.passed);
    Ok(())
}

#[test]
fn zero_reference_distinguishes_exact_cancellation_and_positive_drift() -> KwaversResult<()> {
    let large = 2.0_f64.powi(54);
    for balanced in [[0.0; 3], [large, 0.0, -large]] {
        assert!(check_charge(&[0.0; 3], &balanced, 1.0, 0.0)?.passed);
    }
    let drift = check_charge(&[0.0; 3], &[large, 1.0, -large], 1.0, 1e-6)?;
    assert_eq!(drift.current_value, 1.0);
    assert_eq!(drift.absolute_change, 1.0);
    assert_eq!(drift.relative_error, f64::INFINITY);
    assert!(!drift.passed);
    let violations = ConservationViolationDetector::new(1e-6)
        .detect(&HashMap::from([("charge".into(), drift)]), 1.0)?;
    assert_eq!(violations[0].severity, 1.0);
    Ok(())
}

#[test]
fn permuting_a_resolved_charge_integral_has_zero_drift() -> KwaversResult<()> {
    let large = 2.0_f64.powi(53);
    let reordered = check_charge(
        &[large, 1.0, -large, 256.0],
        &[large, -large, 1.0, 256.0],
        1.0,
        1e-6,
    )?;
    assert_eq!(reordered.initial_value, 257.0);
    assert_eq!(reordered.current_value, 257.0);
    assert_eq!(reordered.relative_error, 0.0);
    assert!(reordered.passed);
    Ok(())
}

#[test]
fn zero_tolerance_rejects_sub_ulp_drift_and_positive_ratio_underflow() -> KwaversResult<()> {
    let large = 2.0_f64.powi(54);
    let drift = check_charge(&[large, 0.0], &[large, 1.0], 1.0, 0.0)?;
    assert_eq!(drift.initial_value, drift.current_value);
    assert_eq!(
        (drift.absolute_change, drift.relative_error, drift.passed),
        (1.0, 2.0_f64.powi(-54), false)
    );

    let large = 2.0_f64.powi(899);
    let tiny = 2.0_f64.powi(-900);
    let underflow = check_charge(&[large, -large], &[tiny, 0.0], 1.0, 0.0)?;
    assert_eq!(
        (
            underflow.absolute_change,
            underflow.relative_error,
            underflow.passed
        ),
        (tiny, f64::from_bits(1), false)
    );
    assert_eq!(
        ConservationViolationDetector::new(0.0)
            .detect(&HashMap::from([("charge".into(), underflow)]), 1.0)?
            .len(),
        1
    );
    Ok(())
}

#[test]
fn largest_finite_error_is_distinct_from_saturation() -> KwaversResult<()> {
    let max = f64::MAX;
    let initial = [1.0, 0.0, 0.0];
    let exact = [max, 1.0, 0.0];
    let result = check_charge(&initial, &exact, 0.5, max)?;
    assert_eq!((result.relative_error, result.passed), (max, true));

    for (current, threshold, severity) in [([max, 1.0, 1.0], max, 1.0), (exact, max / 2.0, 0.5)] {
        let result = check_charge(&initial, &current, 0.5, threshold)?;
        assert!(!result.passed);
        let violations = ConservationViolationDetector::new(threshold)
            .detect(&HashMap::from([("charge".into(), result)]), 1.0)?;
        assert_eq!(
            (violations[0].relative_error, violations[0].severity),
            (max, severity)
        );
    }
    Ok(())
}

#[test]
fn extreme_fields_are_valid_when_integrals_fit() -> KwaversResult<()> {
    let max = f64::MAX;
    let initial = [max, max, -max, -max];
    let reordered = check_charge(&initial, &[-max, max, -max, max], 0.5, 1e-6)?;
    assert_eq!((reordered.relative_error, reordered.passed), (0.0, true));
    let drift = check_charge(&initial, &[max, max, 0.0, 0.0], 0.5, 1e-6)?;
    assert_eq!((drift.relative_error, drift.passed), (0.5, false));
    assert_eq!(drift.current_value, max * 0.25);
    assert_eq!(drift.absolute_change, max * 0.25);
    Ok(())
}

#[test]
fn nonfinite_fields_leave_the_baseline_and_check_count_intact() -> KwaversResult<()> {
    let mut checker = ConservationChecker::new(Grid::new(2, 1, 1, 1.0, 1.0, 1.0)?, 0.125);
    checker.initialize(&charge_values(&[4.0, 4.0]), &["charge"])?;
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let fields = charge_values(&[invalid, 4.0]);
        assert!(checker.initialize(&fields, &["charge"]).is_err());
        assert!(checker.check(&fields, 1.0).is_err());
        assert_eq!(checker.check_count(), 0);
    }
    let boundary = checker.check(&charge_values(&[4.0, 5.0]), 1.0)?;
    assert_eq!(boundary["charge"].initial_value, 8.0);
    assert_eq!(
        (boundary["charge"].relative_error, boundary["charge"].passed),
        (0.125, true)
    );
    Ok(())
}

#[test]
fn a_positive_tolerance_preserves_a_drift_just_above_its_boundary() -> KwaversResult<()> {
    let threshold = 0.25_f64;
    let tiny = f64::from_bits(1);
    let result = check_charge(&[4.0, 0.0], &[5.0, tiny], 1.0, threshold)?;
    assert_eq!(result.absolute_change, 1.0);
    assert_eq!(result.relative_error, threshold.next_up());
    assert!(!result.passed);
    let violations = ConservationViolationDetector::new(threshold)
        .detect(&HashMap::from([("charge".into(), result)]), 1.0)?;
    assert_eq!(violations.len(), 1);
    Ok(())
}
