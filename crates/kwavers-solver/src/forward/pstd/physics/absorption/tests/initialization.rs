use super::{test_k_mag, uniform_symbols, zeros_k_mag};
use crate::forward::pstd::config::{PSTDConfig, PowerLawDispersion};
use crate::forward::pstd::physics::absorption::init::initialize_absorption_operators;
use crate::forward::pstd::PSTDSolver;
use kwavers_core::constants::cavitation::VISCOSITY_WATER;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::constants::DB_TO_NP;
use kwavers_grid::Grid;
use kwavers_medium::absorption::power_law::power_law_db_cm_to_np_omega_m;
use kwavers_medium::HomogeneousMedium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_source::GridSource;

#[test]
fn test_power_law_initialization() {
    use kwavers_medium::AcousticProperties;

    let grid = Grid::new(32, 32, 32, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    medium.set_acoustic_properties(0.75, 1.5, 5.0).unwrap();
    let config = PSTDConfig {
        dt: 1e-7,
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.5,
        },
        ..PSTDConfig::default()
    };

    let k_mag = zeros_k_mag(32, 32, 32);
    let kernel = initialize_absorption_operators(
        &config,
        &grid,
        &medium,
        &k_mag,
        MHZ_TO_HZ,
        SOUND_SPEED_WATER_SIM,
    )
    .unwrap()
    .expect("PowerLaw mode must return Some(AbsorptionKernel)");

    // The existing homogeneous provider keeps its 1 MHz anchor without a config override.
    let reference_loss = 0.75 * 100.0 * 10.0_f64.ln() / 20.0;
    for frequency in [MHZ_TO_HZ, 2.0 * MHZ_TO_HZ] {
        let expected = reference_loss * (frequency / MHZ_TO_HZ).powf(1.5);
        let from_medium = medium.absorption_coefficient(0.0, 0.0, 0.0, &grid, frequency);
        let from_kernel = kernel.alpha_si[[0, 0, 0]] * (TWO_PI * frequency).powf(1.5);
        assert!((from_medium.into_base() - expected).abs() < 1e-12);
        assert!((from_kernel - expected).abs() < 1e-12);
    }

    let expected_tau = -4.246_711_703_873_091e-8;
    let expected_eta = -6.370_067_555_809_639e-5;
    assert!(
        (kernel.tau[[0, 0, 0]] - expected_tau).abs() < 1e-20,
        "tau mismatch: got {}, expected {}",
        kernel.tau[[0, 0, 0]],
        expected_tau
    );
    assert!(
        (kernel.eta[[0, 0, 0]] - expected_eta).abs() < 1e-18,
        "eta mismatch: got {}, expected {}",
        kernel.eta[[0, 0, 0]],
        expected_eta
    );
    assert_eq!(uniform_symbols(&kernel).0[[0, 0, 0]], 0.0);
    assert_eq!(uniform_symbols(&kernel).1[[0, 0, 0]], 0.0);
}

#[test]
fn test_nabla_operators_correct_power() {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let y = 1.5_f64;
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: Some(0.5),
            alpha_power: y,
        },
        ..PSTDConfig::default()
    };

    let dk = TWO_PI / (8.0 * 1e-3);
    let k_mag = test_k_mag(8, 8, 8, dk);
    let k_at_1 = k_mag[[1, 0, 0]];

    let kernel = initialize_absorption_operators(
        &config,
        &grid,
        &medium,
        &k_mag,
        0.0,
        SOUND_SPEED_WATER_SIM,
    )
    .unwrap()
    .expect("PowerLaw mode must return Some(AbsorptionKernel)");

    let expected_n1 = k_at_1.powf(y - 2.0);
    let expected_n2 = k_at_1.powf(y - 1.0);
    assert!(
        (uniform_symbols(&kernel).0[[1, 0, 0]] - expected_n1).abs() < 1e-10 * expected_n1,
        "nabla1 mismatch: got {}, expected {}",
        uniform_symbols(&kernel).0[[1, 0, 0]],
        expected_n1
    );
    assert!(
        (uniform_symbols(&kernel).1[[1, 0, 0]] - expected_n2).abs() < 1e-10 * expected_n2,
        "nabla2 mismatch: got {}, expected {}",
        uniform_symbols(&kernel).1[[1, 0, 0]],
        expected_n2
    );
}

/// # Theorem: Treeby & Cox (2010) τ and η derivation for power-law absorption
///
/// Given α(f) = α_dB [dB/MHz^y/cm] and power y:
///   α_SI = power_law_db_cm_to_np_omega_m(α_dB, y)  [Np/(rad/s)^y / m]
///   τ(r) = −2 · α_SI · c₀^(y−1)                    [Treeby & Cox Eq. 19]
///   η(r) =  2 · α_SI · c₀^y · tan(π·y/2)           [Treeby & Cox Eq. 20]
///
/// When medium.alpha_coefficient() returns 0, init.rs falls through to the config
/// alpha_coeff (0.75).  The expected values below are derived from SSOT constants.
///
/// For config: alpha_coeff=0.75, y=1.5, c0=SOUND_SPEED_WATER_SIM≈1498 m/s:
///   α_SI = 5.482481235081536e-10  (see power_law_db_cm_to_np_omega_m)
///   τ    = −2 · 5.482e-10 · 1498^0.5 = −4.2467e-8
///   η    =  2 · 5.482e-10 · 1498^1.5 · tan(3π/4) = −2 · 5.482e-10 · 57973.6 · 1.0
///         = (negative, magnitude ≈ 6.357e-5)
#[test]
fn test_absorption_model_physics_validation() {
    use kwavers_medium::absorption::power_law::power_law_db_cm_to_np_omega_m;
    use std::f64::consts::PI;

    let grid = Grid::new(16, 16, 16, 1e-4, 1e-4, 1e-4).unwrap();
    let alpha_coeff = 0.75_f64;
    let alpha_power = 1.5_f64;
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: Some(alpha_coeff),
            alpha_power,
        },
        ..Default::default()
    };
    let mut medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    // Set medium alpha_coeff=0.0 so init falls through to config's 0.75.
    medium.set_acoustic_properties(0.0, 1.5, 0.0).unwrap();
    let k_mag = zeros_k_mag(16, 16, 16);
    let kernel = initialize_absorption_operators(
        &config,
        &grid,
        &medium,
        &k_mag,
        MHZ_TO_HZ,
        SOUND_SPEED_WATER_SIM,
    )
    .unwrap()
    .expect("PowerLaw mode must return Some(AbsorptionKernel)");

    // Derive expected τ and η analytically from SSOT constants.
    let c0 = SOUND_SPEED_WATER_SIM;
    let y = alpha_power;
    let alpha_0_si = power_law_db_cm_to_np_omega_m(alpha_coeff, y);
    let expected_tau = -2.0 * alpha_0_si * c0.powf(y - 1.0);
    let expected_eta = 2.0 * alpha_0_si * c0.powf(y) * (PI * y / 2.0).tan();

    assert!(
        (kernel.tau[[0, 0, 0]] - expected_tau).abs() < 1e-20_f64.max(1e-12 * expected_tau.abs()),
        "tau mismatch: got {}, expected {}",
        kernel.tau[[0, 0, 0]],
        expected_tau
    );
    assert!(
        (kernel.eta[[0, 0, 0]] - expected_eta).abs() < 1e-18_f64.max(1e-12 * expected_eta.abs()),
        "eta mismatch: got {}, expected {}",
        kernel.eta[[0, 0, 0]],
        expected_eta
    );
    // Verify sign conventions: τ < 0 (absorbing), η < 0 for y=1.5 (tan(3π/4) = −1)
    assert!(expected_tau < 0.0, "τ must be negative (absorbing)");
    assert!(
        expected_eta < 0.0,
        "η must be negative for y=1.5 (tan(3π/4) = −1)"
    );
}

/// Test Stokes absorption coefficient initialisation against the classical formula.
///
/// # Reference derivation (Blackstock 2000, Fundamentals of Physical Acoustics, Eq. 10-13)
/// ```text
/// α_SI = (4η_s/3 + η_b) / (2ρ₀c₀³)   [Np/(rad/s)²/m]
/// τ    = −2 α_SI · c₀                  [Treeby & Cox (2010) Eq. 19, y=2]
/// η    = 0                              [tan(π) = 0, non-dispersive]
/// ```
/// # Panics
/// - Panics if `Stokes init must succeed`.
/// - Panics if `Stokes mode must return Some(AbsorptionKernel)`.
///
#[test]
fn test_stokes_absorption_tau_matches_classical_formula() {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::Stokes,
        dt: 1e-7,
        ..PSTDConfig::default()
    };

    let dk = TWO_PI / (8.0 * 1e-3);
    let k_mag = test_k_mag(8, 8, 8, dk);
    let kernel = initialize_absorption_operators(
        &config,
        &grid,
        &medium,
        &k_mag,
        0.0,
        SOUND_SPEED_WATER_SIM,
    )
    .expect("Stokes init must succeed")
    .expect("Stokes mode must return Some(AbsorptionKernel)");

    // VISCOSITY_WATER = 1.002e-3 Pa·s (water at 20°C, CRC Handbook) — canonical SSOT value.
    // HomogeneousMedium::new() sets shear_viscosity = VISCOSITY_WATER, bulk = 2.5 × VISCOSITY_WATER.
    let eta_s = VISCOSITY_WATER;
    let eta_b = 2.5 * VISCOSITY_WATER;
    let rho0 = DENSITY_WATER_NOMINAL;
    let c0 = SOUND_SPEED_WATER_SIM;
    let alpha_si = (4.0 * eta_s / 3.0 + eta_b) / (2.0 * rho0 * c0 * c0 * c0);
    let expected_tau = -2.0 * alpha_si * c0;

    for val in kernel.tau.iter() {
        assert!(
            (val - expected_tau).abs() < 1e-24 * expected_tau.abs().max(1e-30),
            "tau cell mismatch: got {val}, expected {expected_tau}"
        );
    }

    for val in kernel.eta.iter() {
        assert_eq!(*val, 0.0, "eta must be zero for Stokes (y=2) absorption");
    }

    assert_eq!(
        uniform_symbols(&kernel).0[[0, 0, 0]],
        0.0,
        "DC nabla1 must be 0"
    );
    assert_eq!(
        uniform_symbols(&kernel).0[[1, 0, 0]],
        1.0,
        "nabla1 must be 1 at non-DC modes (|k|^0 = 1)"
    );

    let expected_n2 = k_mag[[1, 0, 0]];
    assert!(
        (uniform_symbols(&kernel).1[[1, 0, 0]] - expected_n2).abs() < 1e-12 * expected_n2,
        "nabla2 mismatch: got {}, expected {}",
        uniform_symbols(&kernel).1[[1, 0, 0]],
        expected_n2
    );
}

/// Configurations saved before the dispersion option existed still load, as
/// the causal default.
#[test]
fn config_without_dispersion_field_deserializes_as_causal() {
    let mut value = serde_json::to_value(PSTDConfig::default()).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .remove("power_law_dispersion")
        .unwrap();
    let config: PSTDConfig = serde_json::from_value(value).unwrap();
    assert_eq!(config.power_law_dispersion, PowerLawDispersion::Causal);
}

/// A medium whose exponent range is within the strata tolerance takes the
/// midpoint of that range in every voxel, for τ, η, the operators and the
/// thermal exponent alike, rather than the exponent of one sample voxel.
#[test]
fn near_uniform_medium_exponent_resolves_to_its_midpoint_everywhere() {
    use super::super::ExponentSpectrum;
    use kwavers_medium::heterogeneous::HeterogeneousMedium;

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let (alpha0, low, high) = (0.7, 1.5_f64, 1.5 + 5e-7);
    let background = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let mut medium = HeterogeneousMedium::from_homogeneous(&background, &grid)
        .expect("valid homogeneous optical properties");
    medium.use_trilinear_interpolation = false;
    // The `absorption` field stores SI base prefactors (Np/m at the reference
    // frequency), so 0.7 dB/(MHz^y cm) is filled boundary-converted, as the
    // medium's own constructors store it.
    medium.absorption.fill(
        aequitas::systems::si::quantities::ReciprocalLength::from_base(alpha0 * DB_TO_NP * 100.0),
    );

    medium.alpha_power =
        kwavers_medium::heterogeneous::AbsorptionField::from_base(leto::Array3::from_shape_fn(
            [grid.nx, grid.ny, grid.nz],
            |[i, _, _]| if i == 0 { low } else { high },
        ));
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.2,
        },
        ..PSTDConfig::default()
    };
    let k_mag = test_k_mag(8, 8, 8, 1e-3);
    let kernel = initialize_absorption_operators(
        &config,
        &grid,
        &medium,
        &k_mag,
        MHZ_TO_HZ,
        SOUND_SPEED_WATER_SIM,
    )
    .unwrap()
    .unwrap();

    let midpoint = 0.5 * (low + high);
    let ExponentSpectrum::Uniform { exponent, .. } = &kernel.spectrum else {
        panic!("a range within the strata tolerance takes the uniform path");
    };
    assert_eq!(*exponent, midpoint);
    let (nabla1, nabla2) = uniform_symbols(&kernel);
    assert_eq!(nabla1[[1, 0, 0]], k_mag[[1, 0, 0]].powf(midpoint - 2.0));
    assert_eq!(nabla2[[1, 0, 0]], k_mag[[1, 0, 0]].powf(midpoint - 1.0));
    // Every voxel's coefficients use the same expression at the midpoint, so
    // they match bit for bit. A voxel's own exponent would scale τ's c₀^(y−1)
    // by c₀^(±Δy/2) ≈ 1 ± 2.5e-7 · ln c₀ ≈ 1 ± 1.8e-6, far above one rounding.
    let alpha_0_si = power_law_db_cm_to_np_omega_m(alpha0, midpoint);
    let tau = -2.0 * alpha_0_si * SOUND_SPEED_WATER_SIM.powf(midpoint - 1.0);
    let eta = 2.0
        * alpha_0_si
        * SOUND_SPEED_WATER_SIM.powf(midpoint)
        * (std::f64::consts::PI * midpoint / 2.0).tan();
    assert!(kernel.tau.iter().all(|&value| value == tau));
    assert!(kernel.eta.iter().all(|&value| value == eta));
}

#[test]
fn medium_power_law_honors_typed_reference_frequency() {
    use aequitas::systems::si::quantities::{Dimensionless, Frequency, ReciprocalLength};
    use kwavers_medium::heterogeneous::HeterogeneousMedium;
    use kwavers_medium::AcousticProperties;

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(8, 8, 8, false);
    medium.density.fill(DENSITY_WATER_NOMINAL);
    medium.sound_speed.fill(SOUND_SPEED_WATER_SIM);
    medium.alpha_power.fill(Dimensionless::from_base(1.5));
    medium.reference_frequency = Frequency::from_base(2.0e6);
    let loss = ReciprocalLength::from_base(8.634_694);
    medium.absorption.fill(loss);
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.5,
        },
        ..PSTDConfig::default()
    };
    let mut solver =
        PSTDSolver::new(config, grid.clone(), &medium, GridSource::new_empty()).unwrap();

    for (frequency, expected) in [(1.0e6, 8.634_694 / 2.0_f64.powf(1.5)), (2.0e6, 8.634_694)] {
        let from_medium = medium.absorption_coefficient(0.0, 0.0, 0.0, &grid, frequency);
        assert!((from_medium.into_base() - expected).abs() < 1e-12);
        solver.populate_alpha_np_m_at_frequency(TWO_PI * frequency);
        let from_kernel = solver.alpha_np_m().unwrap()[[0, 0, 0]];
        assert!(
            (from_kernel - expected).abs() < 1e-12,
            "{frequency} Hz: kernel {from_kernel} vs reference {expected} Np/m"
        );
    }
}

#[test]
fn explicit_db_power_law_keeps_its_one_mhz_wire_reference() {
    use aequitas::systems::si::quantities::{Dimensionless, Frequency, ReciprocalLength};
    use kwavers_medium::heterogeneous::HeterogeneousMedium;

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(8, 8, 8, false);
    medium.density.fill(DENSITY_WATER_NOMINAL);
    medium.sound_speed.fill(SOUND_SPEED_WATER_SIM);
    medium.alpha_power.fill(Dimensionless::from_base(1.5));
    medium.reference_frequency = Frequency::from_base(2.0e6);
    medium
        .absorption
        .fill(ReciprocalLength::from_base(8.634_694));
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: Some(0.5),
            alpha_power: 2.0,
        },
        ..PSTDConfig::default()
    };
    let mut solver =
        PSTDSolver::new(config, grid.clone(), &medium, GridSource::new_empty()).unwrap();
    for (frequency, scale) in [(1.0e6, 1.0), (2.0e6, 4.0)] {
        let expected = 0.5 * 100.0 * 10.0_f64.ln() / 20.0 * scale;
        solver.populate_alpha_np_m_at_frequency(TWO_PI * frequency);
        let got = solver.alpha_np_m().unwrap()[[0, 0, 0]];
        assert!(
            (got - expected).abs() < 1e-12,
            "{frequency} Hz: {got} vs {expected} Np/m"
        );
    }
}
