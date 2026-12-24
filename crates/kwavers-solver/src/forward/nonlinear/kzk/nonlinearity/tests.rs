use super::*;
use crate::forward::nonlinear::kzk::{DiffractionScheme, KZKConfig, PropagationDirection};
use kwavers_core::constants::fundamental::{
    DENSITY_TISSUE, DENSITY_WATER_NOMINAL, SOUND_SPEED_TISSUE, SOUND_SPEED_WATER_SIM,
};
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::tissue_acoustics::B_OVER_A_WATER;

/// Helper: minimal `KZKConfig` for unit tests of `KzkNonlinearOperator`.
/// Grid dimensions are kept small (1×1×1, nt=4) because `KzkNonlinearOperator::new`
/// allocates a `(nx, ny, nt)` scratch buffer; the nonlinear sub-step math is
/// independent of the grid size for the pure formula tests below.
fn minimal_config(c0: f64, rho0: f64, b_over_a: f64, frequency: f64) -> KZKConfig {
    KZKConfig {
        nx: 1,
        ny: 1,
        nz: 1,
        dx: 1e-3,
        dz: 1e-3,
        propagation_direction: PropagationDirection::Forward,
        dt: 1e-8,
        nt: 4,
        c0,
        rho0,
        b_over_a,
        alpha0: 0.0,
        alpha_power: 1.0,
        include_diffraction: false,
        diffraction_scheme: DiffractionScheme::Parabolic,
        sponge_fraction: None,
        include_absorption: false,
        include_nonlinearity: true,
        frequency,
        speed_map: None,
        ..KZKConfig::default()
    }
}

/// **Theorem (shock distance, Fubini solution):**
///
/// For a monochromatic plane wave of amplitude p₀ and angular frequency ω
/// propagating through a lossless medium with nonlinearity coefficient β,
/// the shock formation distance is:
///
/// ```text
/// z_shock = ρ₀c₀³ / (β · ω · p₀)
/// ```
///
/// Reference: Hamilton MF, Blackstock DT (1998). Nonlinear Acoustics §4.3, eq. (4.3.5).
///
/// **Verification:** with ρ₀ = 1000 kg/m³, c₀ = 1500 m/s, B/A = 5 (β = 3.5),
/// f = 1 MHz (ω = 2π×10⁶ rad/s), p₀ = 10⁵ Pa:
///
/// ```text
/// z_shock = 1000 × 1500³ / (3.5 × 2π×10⁶ × 10⁵)
///         = 3.375×10¹² / (2.199×10¹²)
///         ≈ 1.535 m
/// ```
#[test]
fn shock_distance_matches_analytical_formula() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let b_over_a = 5.0_f64; // water at 25°C (Beyer 1960)
    let frequency = MHZ_TO_HZ; // 1 MHz
    let p0 = 1.0e5_f64; // 100 kPa source amplitude

    let config = minimal_config(c0, rho0, b_over_a, frequency);
    let op = KzkNonlinearOperator::new(&config);

    let z_shock_computed = op.shock_distance(frequency, p0);

    // Analytical: z_shock = ρ₀c₀³ / (β·ω·p₀)
    let beta = 1.0 + b_over_a / 2.0; // = 3.5
    let omega = 2.0 * std::f64::consts::PI * frequency;
    let z_shock_analytic = rho0 * c0.powi(3) / (beta * omega * p0);

    let rel_err = (z_shock_computed - z_shock_analytic).abs() / z_shock_analytic;
    assert!(
        rel_err < 1e-12,
        "shock_distance: computed={z_shock_computed:.6e} analytic={z_shock_analytic:.6e} \
         rel_err={rel_err:.2e} (must be < 1e-12)"
    );
    // Dimensional sanity: should be ~1.535 m for these parameters
    assert!(
        (0.5..5.0).contains(&z_shock_computed),
        "z_shock = {z_shock_computed:.4} m should be in [0.5, 5.0] m for water at 1 MHz"
    );
}

/// **Theorem (shock parameter scaling):**
///
/// The shock parameter σ = z / z_shock satisfies:
///
/// - σ(z = z_shock) = 1.0  exactly (shock formation onset).
/// - σ(z = 0) = 0.0  exactly (no nonlinear distortion at source).
/// - σ is linear in z: σ(2·z_shock) = 2.0.
/// - σ is monotone: σ(z₁) < σ(z₂) for 0 < z₁ < z₂.
///
/// These are direct consequences of the linear formula σ = β·ω·p₀·z/(ρ₀c₀³).
/// (These assertions were previously pinned under the name
/// `goldberg_number`; σ is not Γ — see issue #1251.)
#[test]
fn shock_parameter_at_shock_distance_equals_one() {
    let c0 = SOUND_SPEED_TISSUE;
    let rho0 = DENSITY_TISSUE;
    let b_over_a = 6.5_f64; // soft tissue mid-range (Duck 1990)
    let frequency = 500.0e3_f64; // 500 kHz
    let p0 = 5.0e4_f64; // 50 kPa

    let config = minimal_config(c0, rho0, b_over_a, frequency);
    let op = KzkNonlinearOperator::new(&config);

    let z_shock = op.shock_distance(frequency, p0);

    // σ(z = 0) = 0
    let sigma_at_zero = op.shock_parameter(0.0, frequency, p0);
    assert_eq!(sigma_at_zero, 0.0, "σ(z=0) must be exactly 0");

    // σ(z = z_shock) = 1 to floating-point precision
    let sigma_at_shock = op.shock_parameter(z_shock, frequency, p0);
    assert!(
        (sigma_at_shock - 1.0).abs() < 1e-12,
        "σ(z=z_shock) must equal 1.0; got {sigma_at_shock:.15}"
    );

    // σ(z = 2·z_shock) = 2 (linearity in z)
    let sigma_at_double = op.shock_parameter(2.0 * z_shock, frequency, p0);
    assert!(
        (sigma_at_double - 2.0).abs() < 1e-12,
        "σ(2·z_shock) must equal 2.0; got {sigma_at_double:.15}"
    );

    // σ > 1 past shock formation (post-shock regime)
    let sigma_past_shock = op.shock_parameter(1.1 * z_shock, frequency, p0);
    assert!(
        sigma_past_shock > 1.0,
        "σ must exceed 1 at z = 1.1·z_shock; got {sigma_past_shock:.6}"
    );
}

/// **Theorem (shock parameter increases with amplitude):**
///
/// For fixed z, f, and medium: σ ∝ p₀ (linear in source amplitude).
/// Doubling p₀ halves z_shock and thus doubles σ at any fixed z.
#[test]
fn shock_parameter_scales_linearly_with_amplitude() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let b_over_a = B_OVER_A_WATER;
    let frequency = MHZ_TO_HZ;

    let config = minimal_config(c0, rho0, b_over_a, frequency);
    let op = KzkNonlinearOperator::new(&config);

    let z = 0.5; // fixed observation distance (m)
    let p0_low = 1.0e4_f64;
    let p0_high = 2.0 * p0_low;

    let sigma_low = op.shock_parameter(z, frequency, p0_low);
    let sigma_high = op.shock_parameter(z, frequency, p0_high);

    let ratio = sigma_high / sigma_low;
    assert!(
        (ratio - 2.0).abs() < 1e-12,
        "σ must scale linearly with p₀: ratio={ratio:.15} (expected 2.0)"
    );
}

/// **Theorem (Gol'dberg number):**
///
/// Γ = 1/(α(f₀)·z_shock) compares the absorption length 1/α with the
/// shock formation distance. It is a property of the wave and medium
/// and does **not** depend on the observation distance z — the
/// signature carries no z, in contrast to `shock_parameter`.
///
/// **Verification:** water (ρ₀ = 1000 kg/m³, c₀ = 1500 m/s, B/A = 5,
/// β = 3.5) at f₀ = 1 MHz, p₀ = 100 kPa gives z_shock ≈ 1.535 m;
/// with α(f₀) = 0.025 Np/m, Γ = 1/(0.025 × 1.535) ≈ 26.1: the wave
/// shocks long before absorption can dissipate it. (The pre-fix
/// `goldberg_number(z, …)` returned σ = z/z_shock for this case —
/// 1.0 at z = z_shock, not ≈ 26.)
#[test]
fn goldberg_number_matches_absorption_shock_ratio() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let b_over_a = 5.0_f64; // water at 25°C (Beyer 1960)
    let frequency = MHZ_TO_HZ; // 1 MHz
    let p0 = 1.0e5_f64; // 100 kPa source amplitude
    let alpha_target = 0.025_f64; // α(f₀) in Np/m (water-like at 1 MHz)

    let mut config = minimal_config(c0, rho0, b_over_a, frequency);
    config.include_absorption = true;
    config.alpha_power = 1.5;
    // Set the config prefactor (dB/(cm·MHz^y)) so the crate's power-law
    // convention yields α(f₀) = alpha_target Np/m at the fundamental.
    config.alpha0 = kwavers_medium::absorption::power_law::np_m_to_power_law_db_cm(
        alpha_target,
        frequency,
        config.alpha_power,
    );
    let op = KzkNonlinearOperator::new(&config);

    let gamma = op.goldberg_number(frequency, p0);
    let expected = 1.0 / (alpha_target * op.shock_distance(frequency, p0));
    let rel_err = (gamma - expected).abs() / expected;
    assert!(
        rel_err < 1e-9,
        "Γ must equal 1/(α·z_shock): computed={gamma:.6e} expected={expected:.6e} \
         rel_err={rel_err:.2e}"
    );
    // Literature anchor (issue #1251): Γ ≈ 26 for these water numbers.
    assert!(
        (25.0..27.0).contains(&gamma),
        "Γ = {gamma:.4} should be ≈ 26 for water at 1 MHz, 100 kPa, α = 0.025 Np/m"
    );

    // Holding the prefactor fixed, doubling f₀ doubles 1/z_shock and
    // multiplies α(f₀) by 2^y. A raw or reference-frequency attenuation
    // would incorrectly make Γ double.
    let gamma_at_twice_frequency = op.goldberg_number(2.0 * frequency, p0);
    let expected_ratio = 2.0_f64.powf(1.0 - config.alpha_power);
    assert!((gamma_at_twice_frequency / gamma - expected_ratio).abs() < 1e-12);

    // Γ has no observation coordinate. The z-dependent quantity is σ,
    // which does vary along the path for the same wave:
    let z_shock = op.shock_distance(frequency, p0);
    assert!(
        op.shock_parameter(0.5 * z_shock, frequency, p0)
            < op.shock_parameter(z_shock, frequency, p0),
        "σ must grow with z for the same wave whose Γ is fixed"
    );
}

#[test]
fn goldberg_number_is_infinite_without_absorption() {
    let mut config = minimal_config(SOUND_SPEED_WATER_SIM, DENSITY_WATER_NOMINAL, 5.0, MHZ_TO_HZ);
    for (enabled, alpha0) in [(false, 0.01), (true, 0.0)] {
        config.include_absorption = enabled;
        config.alpha0 = alpha0;
        let op = KzkNonlinearOperator::new(&config);
        assert_eq!(op.goldberg_number(MHZ_TO_HZ, 1.0e5), f64::INFINITY);
    }
}

#[test]
fn goldberg_number_distinguishes_invalid_inputs_from_zero_attenuation() {
    let mut config = minimal_config(SOUND_SPEED_WATER_SIM, DENSITY_WATER_NOMINAL, 5.0, MHZ_TO_HZ);
    config.include_absorption = true;
    config.alpha0 = 0.01;
    let op = KzkNonlinearOperator::new(&config);
    for frequency in [0.0, -MHZ_TO_HZ, f64::NAN, f64::INFINITY] {
        assert!(op.goldberg_number(frequency, 1.0e5).is_nan());
    }
    assert!(op.goldberg_number(MHZ_TO_HZ, -1.0).is_nan());
    assert_eq!(op.goldberg_number(MHZ_TO_HZ, 0.0), 0.0);
}
