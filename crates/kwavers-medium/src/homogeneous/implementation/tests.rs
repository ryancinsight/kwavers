use crate::{
    acoustic::AcousticProperties,
    core::{ArrayAccess, CoreMedium},
    elastic::ElasticProperties,
    thermal::ThermalProperties,
    viscous::ViscousProperties,
};
use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
use kwavers_core::constants::cavitation::VISCOSITY_WATER;
use kwavers_core::constants::fundamental::{
    DENSITY_WATER, DENSITY_WATER_NOMINAL, SOUND_SPEED_AIR, SOUND_SPEED_WATER, SOUND_SPEED_WATER_SIM,
};
use kwavers_core::constants::tissue_acoustics::{DENSITY_BLOOD, SOUND_SPEED_BLOOD};
use kwavers_grid::Grid;

use super::HomogeneousMedium;

#[test]
fn test_water_properties() {
    let grid = Grid::new(10, 10, 10, 0.001, 0.001, 0.001).unwrap();
    let water = HomogeneousMedium::water(&grid);

    assert_eq!(water.density(0, 0, 0).into_base(), DENSITY_WATER);
    assert_eq!(water.sound_speed(0, 0, 0).into_base(), SOUND_SPEED_WATER);
    // VISCOSITY_WATER = 1.002e-3 Pa·s (water at 20°C, CRC Handbook) — canonical SSOT value
    assert_eq!(
        water.viscosity(0.0, 0.0, 0.0, &grid).into_base(),
        VISCOSITY_WATER
    );
}

/// Water absorption unit regression (Szabo 1994): the stored prefactor
/// α₀ = 0.0022 dB/(cm·MHz²) must surface as Np/m after the
/// × 100 [cm/m] × DB_TO_NP [Np/dB] conversion: α(1 MHz) = 0.02533 Np/m.
/// Both the frequency-dependent `absorption_coefficient` and the default
/// `attenuation` must agree at the 1 MHz reference, and α ∝ f² for water.
#[test]
fn water_absorption_is_np_per_m_at_reference() {
    use kwavers_core::constants::acoustic_parameters::{DB_TO_NP, WATER_ABSORPTION_ALPHA_0};
    let grid = Grid::new(4, 4, 4, 0.001, 0.001, 0.001).unwrap();
    let water = HomogeneousMedium::water(&grid);
    let expected = WATER_ABSORPTION_ALPHA_0 * DB_TO_NP * 100.0;
    let alpha_1mhz = water
        .absorption_coefficient(0.0, 0.0, 0.0, &grid, 1.0e6)
        .into_base();
    assert!(
        (alpha_1mhz - expected).abs() <= 1e-12 * expected,
        "alpha(1 MHz) = {alpha_1mhz} Np/m, expected {expected} Np/m"
    );
    let atten_1mhz = water.attenuation(0.0, 0.0, 0.0, 1.0e6, &grid).into_base();
    assert!(
        (atten_1mhz - expected).abs() <= 1e-12 * expected,
        "attenuation(1 MHz) = {atten_1mhz} Np/m, expected {expected} Np/m"
    );
    // Stokes–Kirchhoff f² law: doubling frequency quadruples α.
    let alpha_2mhz = water
        .absorption_coefficient(0.0, 0.0, 0.0, &grid, 2.0e6)
        .into_base();
    assert!((alpha_2mhz - 4.0 * alpha_1mhz).abs() <= 1e-12 * alpha_2mhz);
}

/// Storage-convention agreement (KW-MEDIUM-ABSORPTION-STORAGE-UNITS): the
/// typed point getter and the raw array must agree with
/// `absorption_coefficient` evaluated at the reference frequency — all three
/// report water α(1 MHz) = 0.02533 Np/m (Szabo 1994), never the dB prefactor.
#[test]
fn absorption_point_array_and_coefficient_agree_at_reference() {
    use kwavers_core::constants::acoustic_parameters::WATER_ABSORPTION_ALPHA_0;
    let grid = Grid::new(4, 4, 4, 0.001, 0.001, 0.001).unwrap();
    let water = HomogeneousMedium::water(&grid);
    let expected = WATER_ABSORPTION_ALPHA_0 * DB_TO_NP * 100.0;
    let f_ref = water.reference_frequency().into_base();
    let point = water.absorption(2, 1, 0).into_base();
    assert!(
        (point - expected).abs() <= 1e-12 * expected,
        "absorption() = {point} Np/m, expected {expected} Np/m"
    );
    let array = water.absorption_array()[[2, 1, 0]];
    assert!(
        (array - expected).abs() <= 1e-12 * expected,
        "absorption_array() = {array} Np/m, expected {expected} Np/m"
    );
    let coeff = water
        .absorption_coefficient(0.002, 0.001, 0.0, &grid, f_ref)
        .into_base();
    assert!(
        (coeff - expected).abs() <= 1e-12 * expected,
        "absorption_coefficient(f_ref) = {coeff} Np/m, expected {expected} Np/m"
    );
}

/// γ is by definition Cp/Cv: the default ratio must equal the ratio of
/// the two specific-heat getters (liquid default Cv ≈ Cp gives γ = 1).
#[test]
fn specific_heat_ratio_equals_cp_over_cv() {
    let grid = Grid::new(4, 4, 4, 0.001, 0.001, 0.001).unwrap();
    let water = HomogeneousMedium::water(&grid);
    let cp = water
        .specific_heat_capacity(0.0, 0.0, 0.0, &grid)
        .into_base();
    let cv = water.specific_heat(0.0, 0.0, 0.0, &grid).into_base();
    let gamma = water.specific_heat_ratio(0.0, 0.0, 0.0, &grid).into_base();
    assert!(gamma > 0.0 && (gamma - cp / cv).abs() <= 1e-15);
}

#[test]
fn test_blood_properties() {
    let grid = Grid::new(10, 10, 10, 0.001, 0.001, 0.001).unwrap();
    let blood = HomogeneousMedium::blood(&grid);

    assert_eq!(blood.density(0, 0, 0).into_base(), DENSITY_BLOOD);
    assert_eq!(blood.sound_speed(0, 0, 0).into_base(), SOUND_SPEED_BLOOD);
    assert_eq!(blood.viscosity(0.0, 0.0, 0.0, &grid).into_base(), 3.5e-3);
}

#[test]
fn test_air_properties() {
    let grid = Grid::new(10, 10, 10, 0.001, 0.001, 0.001).unwrap();
    let air = HomogeneousMedium::air(&grid);

    assert_eq!(air.density(0, 0, 0).into_base(), 1.204);
    assert_eq!(air.sound_speed(0, 0, 0).into_base(), SOUND_SPEED_AIR);
}

/// Verifies the closed-form Lamé-from-wave-speeds inversion in
/// `HomogeneousMedium::elastic_homogeneous` against the analytical
/// dispersion relations for an isotropic linear elastic solid:
///
///   c_p = sqrt((λ + 2μ) / ρ)   ⇒   λ + 2μ = ρ·c_p²
///   c_s = sqrt(μ / ρ)          ⇒   μ      = ρ·c_s²
///
/// Test medium uses k-Wave example values (cp=1500, cs=800, ρ=1200).
/// # Panics
/// - Panics if `elastic_homogeneous must succeed for valid speeds`.
///
#[test]
fn test_elastic_homogeneous_lame_inversion_satisfies_dispersion() {
    let grid = Grid::new(8, 8, 8, 1e-4, 1e-4, 1e-4).unwrap();
    let cp = SOUND_SPEED_WATER_SIM;
    let cs = 800.0_f64;
    let rho = 1200.0_f64;

    let med = HomogeneousMedium::elastic_homogeneous(rho, cp, cs, &grid)
        .expect("elastic_homogeneous must succeed for valid speeds");

    // Lamé parameters per closed form
    let mu = med.lame_mu_value();
    let lambda = med.lame_lambda_value();
    assert!(
        (mu - rho * cs * cs).abs() < 1e-6,
        "μ mismatch: {} vs {}",
        mu,
        rho * cs * cs
    );
    assert!(
        (lambda - rho * (cp * cp - 2.0 * cs * cs)).abs() < 1e-6,
        "λ mismatch: {} vs {}",
        lambda,
        rho * (cp * cp - 2.0 * cs * cs),
    );

    // Dispersion-relation round-trip: ElasticProperties::compressional_wave_speed
    // and shear_wave_speed must recover the input speeds within float epsilon.
    let cp_back = med
        .compressional_wave_speed(0.0, 0.0, 0.0, &grid)
        .into_base();
    let cs_back = med.shear_wave_speed(0.0, 0.0, 0.0, &grid).into_base();
    assert!(
        (cp_back - cp).abs() < 1e-9,
        "c_p round-trip: got {}",
        cp_back
    );
    assert!(
        (cs_back - cs).abs() < 1e-9,
        "c_s round-trip: got {}",
        cs_back
    );
}

/// Fluid limit: c_s = 0 must yield μ = 0 and λ = ρ·c_p² (acoustic bulk
/// modulus). Verifies that an elastic medium with zero shear support
/// reduces to a fluid identically.
/// # Panics
/// - Panics if `c_s = 0 must be permitted (fluid limit)`.
///
#[test]
fn test_elastic_homogeneous_fluid_limit_zero_shear_speed() {
    let grid = Grid::new(8, 8, 8, 1e-4, 1e-4, 1e-4).unwrap();
    let cp = SOUND_SPEED_WATER_SIM;
    let rho = DENSITY_WATER_NOMINAL;

    let med = HomogeneousMedium::elastic_homogeneous(rho, cp, 0.0, &grid)
        .expect("c_s = 0 must be permitted (fluid limit)");
    assert_eq!(med.lame_mu_value(), 0.0);
    assert!(
        (med.lame_lambda_value() - rho * cp * cp).abs() < 1e-6,
        "λ should equal bulk modulus K = ρ·c_p² in fluid limit; got {}",
        med.lame_lambda_value(),
    );
    assert!(med.shear_wave_speed(0.0, 0.0, 0.0, &grid).into_base().abs() < 1e-12);
    assert!(
        (med.compressional_wave_speed(0.0, 0.0, 0.0, &grid)
            .into_base()
            - cp)
            .abs()
            < 1e-9
    );
}

/// Stability bound: c_s > c_p / √2 violates λ ≥ 0 (Poisson ratio ν < 0
/// auxetic regime is rejected by `elastic_homogeneous`). The constructor
/// must return `None` rather than producing an unstable medium.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_elastic_homogeneous_rejects_unstable_speeds() {
    let grid = Grid::new(4, 4, 4, 1e-4, 1e-4, 1e-4).unwrap();
    // c_s² · 2 > c_p² ⇒ λ < 0 — must reject
    let res = HomogeneousMedium::elastic_homogeneous(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        1200.0,
        &grid,
    );
    assert!(
        res.is_none(),
        "Unstable elastic configuration must be rejected"
    );

    // Density / speed positivity
    assert!(
        HomogeneousMedium::elastic_homogeneous(0.0, SOUND_SPEED_WATER_SIM, 800.0, &grid).is_none()
    );
    assert!(
        HomogeneousMedium::elastic_homogeneous(DENSITY_WATER_NOMINAL, 0.0, 800.0, &grid).is_none()
    );
    assert!(HomogeneousMedium::elastic_homogeneous(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        -1.0,
        &grid
    )
    .is_none());

    // NaN / Inf rejection
    assert!(
        HomogeneousMedium::elastic_homogeneous(f64::NAN, SOUND_SPEED_WATER_SIM, 800.0, &grid)
            .is_none()
    );
    assert!(HomogeneousMedium::elastic_homogeneous(
        DENSITY_WATER_NOMINAL,
        f64::INFINITY,
        800.0,
        &grid
    )
    .is_none());
}

/// Lazy cache arrays must not be allocated in the constructor; they are
/// realized only when `ArrayAccess` views are requested, and must contain the
/// scalar values broadcast over the full grid shape. Updating acoustic
/// properties must invalidate and rebuild the caches.
#[test]
fn lazy_cache_arrays_are_realized_on_demand_with_grid_shape() {
    let grid = Grid::new(5, 6, 7, 1e-4, 1e-4, 1e-4).unwrap();
    let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.1, 1.0, &grid);

    let rho_view = medium.density_array();
    assert_eq!(rho_view.shape(), [5, 6, 7]);
    assert!((rho_view[[2, 3, 4]] - 1000.0).abs() < 1e-12);

    let c_view = medium.sound_speed_array();
    assert_eq!(c_view.shape(), [5, 6, 7]);
    assert!((c_view[[1, 2, 3]] - 1500.0).abs() < 1e-12);

    let alpha_view = medium.absorption_array();
    assert_eq!(alpha_view.shape(), [5, 6, 7]);

    let nl_view = medium.nonlinearity_array();
    assert_eq!(nl_view.shape(), [5, 6, 7]);

    // Cache invalidation: after updating acoustic properties the new scalar
    // values must be reflected in the rebuilt arrays.
    medium
        .set_acoustic_properties(0.5, 1.2, 3.0)
        .expect("valid acoustic properties");
    // Np/m storage: the dB/cm prefactor value converted once (storage
    // convention in `crate::core`).
    let expected_alpha = 0.5
        * (kwavers_core::constants::REFERENCE_FREQUENCY_HZ / kwavers_core::constants::MHZ_TO_HZ)
            .powf(1.2)
        * DB_TO_NP
        * 100.0;
    assert!((medium.absorption_array()[[0, 0, 0]] - expected_alpha).abs() < 1e-12);
    assert!((medium.nonlinearity_array()[[0, 0, 0]] - 3.0).abs() < 1e-12);
}

/// Overflowing prefactors are rejected before any scalar or cache changes.
/// `α₀ = f64::MAX` is `+Inf` Np/m at 1 MHz. A finite `f64::MAX/32` stays
/// representable through one octave and must match the typed getters and the
/// uniform absorption array. `α₀ = 0` with an overflowing exponent is exactly
/// zero at 1 MHz and 2 MHz, not `0 * Inf`.
#[test]
fn set_acoustic_properties_rejects_overflow_and_keeps_zero_exact() {
    let grid = Grid::new(2, 2, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HomogeneousMedium::water(&grid);
    let power_before = medium.alpha_power(0.0, 0.0, 0.0, &grid);
    let nonlinearity_before = medium.nonlinearity_coefficient();
    let cached_before = medium.absorption_array()[[0, 0, 0]];

    assert!(medium
        .set_acoustic_properties(f64::MAX, 1.0, nonlinearity_before)
        .is_err());
    assert_eq!(medium.alpha_power(0.0, 0.0, 0.0, &grid), power_before);
    assert_eq!(medium.nonlinearity_coefficient(), nonlinearity_before);
    assert_eq!(medium.absorption_array()[[0, 0, 0]], cached_before);

    let alpha0 = f64::MAX / 32.0;
    medium
        .set_acoustic_properties(alpha0, 1.0, nonlinearity_before)
        .expect("MAX/32 at one octave is finite");
    let at_1mhz = alpha0 * DB_TO_NP * 100.0;
    let at_2mhz = at_1mhz * 2.0;
    assert_eq!(
        medium
            .absorption_coefficient(0.0, 0.0, 0.0, &grid, 1.0e6)
            .into_base()
            .to_bits(),
        at_1mhz.to_bits()
    );
    assert_eq!(
        medium
            .absorption_coefficient(0.0, 0.0, 0.0, &grid, 2.0e6)
            .into_base()
            .to_bits(),
        at_2mhz.to_bits()
    );
    assert_eq!(
        medium.absorption_array()[[1, 0, 0]].to_bits(),
        at_1mhz.to_bits()
    );
    assert_eq!(
        medium.absorption(0, 0, 0).into_base().to_bits(),
        at_1mhz.to_bits()
    );

    medium
        .set_acoustic_properties(0.0, 1024.0, nonlinearity_before)
        .expect("zero prefactor is defined for every exponent");
    assert_eq!(
        medium
            .absorption_coefficient(0.0, 0.0, 0.0, &grid, 1.0e6)
            .into_base(),
        0.0
    );
    assert_eq!(
        medium
            .absorption_coefficient(0.0, 0.0, 0.0, &grid, 2.0e6)
            .into_base(),
        0.0
    );
    assert_eq!(medium.absorption(0, 0, 0).into_base(), 0.0);
    assert_eq!(medium.absorption_array()[[0, 1, 0]], 0.0);
    assert_eq!(medium.alpha_power(0.0, 0.0, 0.0, &grid), 1024.0);
}

/// `set_lame_parameters` must reject non-finite, negative-μ, or negative-λ
/// values; valid pairs must be applied verbatim.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_set_lame_parameters_validation_and_assignment() {
    let grid = Grid::new(4, 4, 4, 1e-4, 1e-4, 1e-4).unwrap();
    let mut med = HomogeneousMedium::water(&grid);

    // Valid assignment is applied verbatim
    med.set_lame_parameters(2.2e9, 0.0).unwrap();
    assert_eq!(med.lame_lambda_value(), 2.2e9);
    assert_eq!(med.lame_mu_value(), 0.0);

    // Negative μ rejected
    assert!(med.set_lame_parameters(2.2e9, -1.0).is_err());
    // Negative λ rejected
    assert!(med.set_lame_parameters(-1.0, 1.0e9).is_err());
    // Non-finite rejected
    assert!(med.set_lame_parameters(f64::NAN, 1.0e9).is_err());
    assert!(med.set_lame_parameters(1.0e9, f64::INFINITY).is_err());

    // Original valid values must remain untouched after rejected setter calls
    assert_eq!(med.lame_lambda_value(), 2.2e9);
    assert_eq!(med.lame_mu_value(), 0.0);
}
