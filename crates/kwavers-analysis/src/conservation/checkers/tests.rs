//! Unit tests for `ConservationChecker` and associated types.

use std::collections::HashMap;

use leto::Array3;

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;

use crate::conservation::detectors::ConservationViolationDetector;

use super::checker::ConservationChecker;
use super::types::AnalysisConservationLaw;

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

#[test]
fn cancellation_error_is_relative_to_the_initial_l1_scale() -> KwaversResult<()> {
    let mut fields = HashMap::from([("momentum".to_string(), Array3::zeros((2, 2, 2)))]);
    // Exact signed integrals before multiplying by cell volume: 0 initially,
    // then scale/8 and scale/2. The fixed initial L1 sum is 2 * scale.
    for (spacing, scale) in [
        (0.5, 1.0),
        (0.25, 2.0_f64.powi(-330)),
        (0.125, 2.0_f64.powi(330)),
    ] {
        let grid = Grid::new(2, 2, 2, spacing, spacing, spacing)?;
        let cell_volume = grid.cell_volume();
        let mut checker = ConservationChecker::new(grid, 0.125);
        let field = fields.get_mut("momentum").unwrap();
        field[[0, 0, 0]] = scale;
        field[[1, 0, 0]] = -scale;
        field[[0, 1, 0]] = 0.0;

        let initial = checker.initialize(&fields, &["momentum"])?;
        assert_eq!(initial["momentum"].integral, 0.0);
        assert_eq!(initial["momentum"].magnitude, scale);

        fields.get_mut("momentum").unwrap()[[0, 1, 0]] = scale / 8.0;
        let small = checker.check(&fields, 1.0)?;
        assert_eq!(small["momentum"].relative_error, 0.0625);
        assert_eq!(small["momentum"].absolute_change, scale / 8.0 * cell_volume);
        assert!(small["momentum"].passed);

        fields.get_mut("momentum").unwrap()[[0, 1, 0]] = scale / 2.0;
        let large = checker.check(&fields, 2.0)?;
        assert_eq!(large["momentum"].relative_error, 0.25);
        assert_eq!(large["momentum"].absolute_change, scale / 2.0 * cell_volume);
        assert!(!large["momentum"].passed);
        let violations = ConservationViolationDetector::new(0.125).detect(&large, 2.0)?;
        assert_eq!(violations[0].severity, 0.5);
    }
    Ok(())
}

#[test]
fn initially_zero_fields_pass_only_with_zero_net_change() -> KwaversResult<()> {
    let grid = Grid::new(2, 2, 2, 0.5, 0.25, 0.125)?;
    let mut checker = ConservationChecker::new(grid.clone(), 1e-6);
    let mut fields = HashMap::from([("charge".to_string(), Array3::zeros((2, 2, 2)))]);
    checker.initialize(&fields, &["charge"])?;

    let unchanged = checker.check(&fields, 0.0)?;
    assert!(unchanged["charge"].passed);
    assert_eq!(unchanged["charge"].relative_error, 0.0);

    let field = fields.get_mut("charge").unwrap();
    field[[0, 0, 0]] = 8.0;
    field[[1, 0, 0]] = -8.0;
    let balanced = checker.check(&fields, 1.0)?;
    assert!(balanced["charge"].passed);
    assert_eq!(balanced["charge"].relative_error, 0.0);

    fields.get_mut("charge").unwrap()[[0, 0, 0]] = 4.0;
    let drifted = checker.check(&fields, 2.0)?;
    assert!(!drifted["charge"].passed);
    assert_eq!(drifted["charge"].absolute_change, 0.0625);
    assert_eq!(drifted["charge"].relative_error, f64::MAX);
    let mut detector = ConservationViolationDetector::new(1e-6);
    let violations = detector.detect(&drifted, 2.0)?;
    assert_eq!(violations[0].severity, 1.0);
    assert_eq!(detector.statistics().critical_violations, 1);

    let mut exact = ConservationChecker::new(grid, 0.0);
    let field = fields.get_mut("charge").unwrap();
    field[[0, 0, 0]] = 2.0_f64.powi(899);
    field[[1, 0, 0]] = -field[[0, 0, 0]];
    exact.initialize(&fields, &["charge"])?;
    let field = fields.get_mut("charge").unwrap();
    field[[0, 0, 0]] = 2.0_f64.powi(-900);
    field[[1, 0, 0]] = 0.0;
    let underflow = exact.check(&fields, 3.0)?;
    assert!(underflow["charge"].absolute_change > 0.0);
    assert_eq!(
        ConservationViolationDetector::new(0.0)
            .detect(&underflow, 3.0)?
            .len(),
        1
    );
    Ok(())
}

#[test]
fn non_finite_fields_are_rejected_without_changing_the_baseline_or_count() -> KwaversResult<()> {
    use kwavers_core::error::KwaversError;

    let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0)?;
    let mut checker = ConservationChecker::new(grid, 0.125);
    let mut fields = HashMap::from([("density".to_string(), Array3::ones((2, 2, 2)))]);
    checker.initialize(&fields, &["density"])?;

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        fields.get_mut("density").unwrap()[[0, 0, 0]] = invalid;
        assert!(
            matches!(checker.initialize(&fields, &["density"]), Err(KwaversError::InvalidInput(message)) if message.contains("density"))
        );
        assert!(
            matches!(checker.check(&fields, 1.0), Err(KwaversError::InvalidInput(message)) if message.contains("density"))
        );
        assert_eq!(checker.check_count(), 0);
    }
    fields.get_mut("density").unwrap()[[0, 0, 0]] = 2.0;
    let boundary = checker.check(&fields, 1.0)?;
    assert_eq!(boundary["density"].initial_value, 8.0);
    assert_eq!(boundary["density"].relative_error, 0.125);
    assert!(boundary["density"].passed);
    Ok(())
}

#[test]
fn nearly_cancelling_field_uses_its_initial_absolute_integral() -> KwaversResult<()> {
    let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0)?;
    let mut checker = ConservationChecker::new(grid, 0.01);
    let mut charge = Array3::ones((2, 1, 1));
    charge[[1, 0, 0]] = -1.0 + f64::EPSILON;
    let mut fields = HashMap::from([("charge".to_owned(), charge)]);
    checker.initialize(&fields, &["charge"])?;

    fields.get_mut("charge").unwrap()[[0, 0, 0]] = 1.125;
    let results = checker.check(&fields, 0.0)?;
    let result = &results["charge"];
    assert!((result.relative_error - 0.0625).abs() < 1e-14);
    assert!(!result.passed);

    Ok(())
}

#[test]
fn resolved_signed_integral_keeps_net_normalization_at_any_scale() -> KwaversResult<()> {
    for unit_scale in [1.0, 1e-20] {
        let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0)?;
        let mut checker = ConservationChecker::new(grid, 0.5);
        let mut charge = Array3::from_elem((2, 1, 1), 4.0 * unit_scale);
        charge[[1, 0, 0]] = -3.0 * unit_scale;
        let mut fields = HashMap::from([("charge".to_owned(), charge)]);
        checker.initialize(&fields, &["charge"])?;

        fields.get_mut("charge").unwrap()[[0, 0, 0]] = 5.0 * unit_scale;
        let results = checker.check(&fields, 0.0)?;
        let result = &results["charge"];
        assert!((result.relative_error - 1.0).abs() < 1e-14);
        assert!(!result.passed);
    }

    Ok(())
}
