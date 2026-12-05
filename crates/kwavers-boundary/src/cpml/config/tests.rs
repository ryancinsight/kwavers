use super::*;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::error::{KwaversError, KwaversResult};

fn assert_invalid_dimension<T>(result: KwaversResult<T>, dim: usize) {
    match result {
        Err(KwaversError::InvalidInput(message)) => {
            assert_eq!(message, format!("CPML dimension {dim} out of range [0, 2]"));
        }
        Err(error) => panic!("expected invalid-dimension error, got {error:?}"),
        Ok(_) => panic!("expected invalid-dimension error for dim={dim}"),
    }
}

/// `PerDimensionPML::get` must return `Err` for dimension > 2, not panic.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_per_dimension_pml_invalid_dim_returns_err() {
    let pml = PerDimensionPML::uniform(20);
    assert_eq!(pml.get(0).unwrap(), 20);
    assert_eq!(pml.get(1).unwrap(), 20);
    assert_eq!(pml.get(2).unwrap(), 20);
    assert_invalid_dimension(pml.get(3), 3);
    assert_invalid_dimension(pml.get(99), 99);
}

/// `PerDimensionAlpha::get` must return `Err` for dimension > 2, not panic.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_per_dimension_alpha_invalid_dim_returns_err() {
    let alpha = PerDimensionAlpha::uniform(2.0);
    assert_eq!(alpha.get(0).unwrap().to_bits(), 2.0_f64.to_bits());
    assert_eq!(alpha.get(1).unwrap().to_bits(), 2.0_f64.to_bits());
    assert_eq!(alpha.get(2).unwrap().to_bits(), 2.0_f64.to_bits());
    assert_invalid_dimension(alpha.get(3), 3);
}

/// `CPMLConfig::sigma_factor_for_dimension` and `thickness_for_dimension`
/// must propagate the error from `PerDimensionAlpha::get` / `PerDimensionPML::get`.
#[test]
fn test_cpml_config_dimension_methods_invalid_dim_returns_err() {
    let cfg = CPMLConfig::default();
    assert_invalid_dimension(cfg.sigma_factor_for_dimension(3), 3);
    assert_invalid_dimension(cfg.thickness_for_dimension(3), 3);
    assert_invalid_dimension(
        cfg.theoretical_reflection_for_dimension(3, 1.0, 1e-3, SOUND_SPEED_WATER_SIM),
        3,
    );
}

#[test]
fn test_cpml_config_dimension_methods_preserve_axis_values() {
    let cfg = CPMLConfig::default()
        .with_pml_size(4, 7, 11)
        .with_alpha_xyz(1.25, 2.5, 5.0);

    assert_eq!(cfg.thickness_for_dimension(0).unwrap(), 4);
    assert_eq!(cfg.thickness_for_dimension(1).unwrap(), 7);
    assert_eq!(cfg.thickness_for_dimension(2).unwrap(), 11);
    assert_eq!(
        cfg.sigma_factor_for_dimension(0).unwrap().to_bits(),
        1.25_f64.to_bits()
    );
    assert_eq!(
        cfg.sigma_factor_for_dimension(1).unwrap().to_bits(),
        2.5_f64.to_bits()
    );
    assert_eq!(
        cfg.sigma_factor_for_dimension(2).unwrap().to_bits(),
        5.0_f64.to_bits()
    );
    assert_eq!(cfg.sigma_factor.to_bits(), 5.0_f64.to_bits());
}

/// The per-dimension estimate uses the R₀-derived `σ_max` for that axis,
/// so the axis depth cancels: every axis reports `R(θ) = R₀^cosθ`,
/// independent of its thickness. (The previous version of this test
/// recomputed its expectation with the same dimensionally inconsistent
/// formula it was testing and asserted bit-equality at 0.0.)
#[test]
fn test_theoretical_reflection_for_dimension_uses_axis_thickness() {
    let cfg = CPMLConfig::default().with_pml_size(2, 3, 5).with_alpha(2.0);
    let dx = 1.0e-3;
    let sound_speed = SOUND_SPEED_WATER_SIM;
    let r0 = cfg.target_reflection;

    for dim in 0..3 {
        let at_normal = cfg
            .theoretical_reflection_for_dimension(dim, 1.0, dx, sound_speed)
            .unwrap();
        assert!(
            (at_normal - r0).abs() / r0 < 1e-9,
            "dim {dim}: R(0) = {at_normal:e} should equal R0 = {r0:e}"
        );
        let at_sixty = cfg
            .theoretical_reflection_for_dimension(dim, 0.5, dx, sound_speed)
            .unwrap();
        let expected = r0.sqrt();
        assert!(
            (at_sixty - expected).abs() / expected < 1e-9,
            "dim {dim}: R(60°) = {at_sixty:e} should equal sqrt(R0) = {expected:e}"
        );
    }
}
