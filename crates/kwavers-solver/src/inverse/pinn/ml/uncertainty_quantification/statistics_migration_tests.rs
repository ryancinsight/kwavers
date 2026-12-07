#[test]
fn tyche_migration_preserves_certified_population_variance() {
    let summary = summarize_predictions(&[
        vec![10_000_001.0],
        vec![10_000_002.0],
        vec![10_000_003.0],
    ])
    .expect("representable statistics");
    assert_eq!(summary.means[0].to_bits(), 10_000_002.0_f32.to_bits());
    let expected = 2.0_f32 / 3.0;
    assert!((summary.variances[0] - expected).abs() <= 2.0 * f32::EPSILON);
    assert!((summary.mean_variance - expected).abs() <= 2.0 * f32::EPSILON);
}

#[test]
fn tyche_migration_does_not_require_variance_of_variances() {
    let s = 2.0_f32.powi(62);
    let summary = summarize_predictions(&[vec![0.0, -s], vec![0.0, s]])
        .expect("each variance and their mean are representable");
    assert_eq!(summary.variances[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(summary.variances[1].to_bits(), 2.0_f32.powi(124).to_bits());
    assert_eq!(summary.mean_variance.to_bits(), 2.0_f32.powi(123).to_bits());
}
