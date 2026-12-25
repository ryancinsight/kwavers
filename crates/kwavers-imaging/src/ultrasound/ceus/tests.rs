//! Tests for CEUS domain definitions.

use super::microbubble::Microbubble;
use kwavers_core::constants::fundamental::{ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL};
use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

/// Cross-section must be strictly positive for any physical frequency.
/// # Panics
/// - Panics if an internal precondition is violated.
///
#[test]
fn test_scattering_cross_section_positive() {
    let mb = Microbubble::sono_vue(); // 1.5 µm radius
    for &f_mhz in &[1.0f64, 2.0, 3.0, 5.0, 10.0] {
        let sigma = mb.scattering_cross_section(f_mhz * MHZ_TO_HZ);
        assert!(
            sigma > 0.0 && sigma.is_finite(),
            "σ_s must be positive and finite at {f_mhz} MHz, got {sigma:.3e}"
        );
    }
}

/// Cross-section approaches geometric limit at high frequency and exceeds the Rayleigh tail.
#[test]
fn test_scattering_peak_near_resonance() {
    let mb = Microbubble::sono_vue();
    let f_r = mb.resonance_frequency(ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL);
    let sigma_res = mb.scattering_cross_section(f_r);
    let sigma_low = mb.scattering_cross_section(f_r * 0.1);
    let sigma_far = mb.scattering_cross_section(f_r * 10.0);
    let geo = FOUR_PI * mb.radius_eq * mb.radius_eq;
    assert!(
        sigma_res > sigma_low,
        "σ_s(f_r)={sigma_res:.3e} must exceed σ_s(0.1·f_r)={sigma_low:.3e}"
    );
    assert!(
        sigma_far <= geo * 1.05,
        "high-frequency σ_s(10·f_r)={sigma_far:.3e} must be bounded by geometric 4πR²={geo:.3e}"
    );
}

/// σ_s must use c_L=1480 m/s (water), not 343 m/s (air).
#[test]
fn test_scattering_uses_water_sound_speed() {
    let mb = Microbubble::sono_vue();
    let f_r = mb.resonance_frequency(ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL);
    let sigma_res = mb.scattering_cross_section(f_r);
    let geo = FOUR_PI * mb.radius_eq * mb.radius_eq;
    assert!(
        sigma_res < 200.0 * geo,
        "Implausibly large σ_s={sigma_res:.3e} suggests wrong sound speed"
    );
    assert!(sigma_res > 0.0, "σ_s must be positive");
}

/// Above resonance, damped monopole cross-section rises monotonically toward the geometric limit 4πR² when overdamped.
#[test]
fn test_scattering_above_resonance_bounded_by_geometric_limit() {
    let mb = Microbubble::sono_vue();
    let f_r = mb.resonance_frequency(ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL);
    let geo = FOUR_PI * mb.radius_eq * mb.radius_eq;
    let s1 = mb.scattering_cross_section(f_r * 1.5);
    let s2 = mb.scattering_cross_section(f_r * 3.0);
    assert!(s1 > 0.0 && s1 <= geo * 1.05);
    assert!(s2 > 0.0 && s2 <= geo * 1.05);
}

/// At resonance Ω = 1, the damped monopole cross-section reduces to `σ_s(ω₀) = 4π R² / δ_tot²`
/// (Medwin 1977; Leighton Eq. 3.165).
#[test]
fn test_scattering_resonance_matches_closed_form() {
    use kwavers_core::constants::cavitation::VISCOSITY_WATER;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER;
    use std::f64::consts::PI;

    let mb = Microbubble::sono_vue();
    let r = mb.radius_eq;
    let c_l = SOUND_SPEED_WATER;
    let rho_l = DENSITY_WATER_NOMINAL;
    let mu_l = VISCOSITY_WATER;
    let omega0 = 2.0 * PI * mb.resonance_frequency(ATMOSPHERIC_PRESSURE, rho_l);

    // Independent δ_tot (Church 1995 A3–A5).
    let delta_rad = omega0 * r / c_l;
    let delta_vis = 4.0 * mu_l / (omega0 * rho_l * r * r);
    let delta_sh = 4.0 * mb.shell_thickness * mb.shell_viscosity / (omega0 * rho_l * r * r * r);
    let delta_tot = delta_rad + delta_vis + delta_sh;

    let expected = FOUR_PI * r * r / (delta_tot * delta_tot);
    let f_r = mb.resonance_frequency(ATMOSPHERIC_PRESSURE, rho_l);
    let actual = mb.scattering_cross_section(f_r);
    assert!(
        (actual - expected).abs() / expected < 1e-9,
        "resonance σ_s {actual:.6e} vs closed form {expected:.6e}"
    );
}

/// Well below resonance (Ω ≪ 1), Rayleigh scattering yields `σ_s ≈ 4π R² Ω⁴ ∝ ω⁴`,
/// so doubling frequency multiplies the cross-section by 16.
#[test]
fn test_scattering_low_frequency_omega_fourth_scaling() {
    let mb = Microbubble::sono_vue();
    let f_r = mb.resonance_frequency(ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL);
    let f = f_r / 1000.0;
    let s1 = mb.scattering_cross_section(f);
    let s2 = mb.scattering_cross_section(2.0 * f);
    assert!(
        (s2 / s1 - 16.0).abs() < 0.05,
        "low-frequency Rayleigh σ_s must scale as ω⁴ (ratio≈16): got {}",
        s2 / s1
    );
}
