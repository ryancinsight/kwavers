use super::assembler::BurtonMillerAssembler;
use super::config::BurtonMillerConfig;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_math::fft::Complex64;

#[test]
fn test_burton_miller_config_creation() {
    let cfg = BurtonMillerConfig::new(100_000.0, SOUND_SPEED_WATER_SIM);
    assert!(cfg.wavenumber > 0.0);
    assert!(cfg.coupling_alpha.norm() > 0.0);
}

#[test]
fn test_burton_miller_config_custom_alpha() {
    let cfg = BurtonMillerConfig::new(100_000.0, SOUND_SPEED_WATER_SIM)
        .with_coupling_alpha(Complex64::new(0.0, 1.0));
    assert_eq!(cfg.coupling_alpha, Complex64::new(0.0, 1.0));
}

#[test]
fn test_assembler_creation() {
    let cfg = BurtonMillerConfig::new(100_000.0, SOUND_SPEED_WATER_SIM);
    let _assembler = BurtonMillerAssembler::new(cfg);
}

/// Parallel normals n_x = n_y = ẑ, field point y above collocation x.
/// ∂²G/(∂n_x ∂n_y) = G * [k² + 2ik/r − 2/r²]
/// # Panics
/// - Panics if assertion fails: `parallel normals: |result − expected| = {:.3e}`.
///
#[test]
fn test_hypersingular_parallel_normals_matches_formula() {
    let k = 2.0_f64;
    let r = 1.0_f64;
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [0.0_f64, 0.0, r];
    let nx = [0.0_f64, 0.0, 1.0];
    let ny = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(k, &collocation, &point, &ny, &nx);
    let (g, _) = crate::forward::bem::green::green_helmholtz(k, collocation, point);
    let expected = g * Complex64::new(k * k - 2.0 / (r * r), 2.0 * k / r);
    let diff = (result - expected).norm();
    assert!(
        diff < 1e-12,
        "parallel normals: |result − expected| = {:.3e}",
        diff
    );
}

/// Static limit k=0: ∂²G/(∂n_x ∂n_y) = (nxny − 3coscos)/(4πr³).
/// # Panics
/// - Panics if assertion fails: `static limit: |result − expected| = {:.3e}`.
///
#[test]
fn test_hypersingular_static_limit_matches_dipole_kernel() {
    let k = 0.0_f64;
    let r = 2.0_f64;
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [r, 0.0, 0.0];
    let nx = [0.0_f64, 0.0, 1.0];
    let ny = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(k, &collocation, &point, &ny, &nx);
    let g_static = 1.0 / (FOUR_PI * r);
    let expected = Complex64::new(g_static / (r * r), 0.0);
    let diff = (result - expected).norm();
    assert!(
        diff < 1e-14,
        "static limit: |result − expected| = {:.3e}",
        diff
    );
}

/// Perpendicular normals → result ≈ 0.
/// # Panics
/// - Panics if an internal precondition is violated.
///
#[test]
fn test_hypersingular_all_perpendicular_is_zero() {
    let k = 5.0_f64;
    let r = 1.5_f64;
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [r, 0.0, 0.0];
    let nx = [0.0_f64, 1.0, 0.0];
    let ny = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(k, &collocation, &point, &ny, &nx);
    assert!(
        result.norm() < 1e-14,
        "all-perpendicular: expected 0, got {:.3e}",
        result.norm()
    );
}

/// Near-singularity guard: r < 1e-10 returns exactly zero.
/// # Panics
/// - Panics if an internal precondition is violated.
///
#[test]
fn test_hypersingular_near_singular_returns_zero() {
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [1e-11_f64, 0.0, 0.0];
    let n = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(2.0, &collocation, &point, &n, &n);
    assert_eq!(result, Complex64::new(0.0, 0.0));
}
