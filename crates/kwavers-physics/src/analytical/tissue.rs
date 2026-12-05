//! Tissue acoustical properties for book chapter ch12.
//!
//! Covers: water sound speed and density vs temperature, B/A nonlinearity
//! parameters, power-law tissue absorption, Kramers–Kronig dispersion, and
//! a canonical tissue-property database.

use kwavers_core::constants::acoustic_parameters::{BONE_DENSITY, SOUND_SPEED_SKULL};
use kwavers_core::constants::fundamental::{
    DENSITY_TISSUE, DENSITY_WATER, SOUND_SPEED_TISSUE, SOUND_SPEED_WATER,
};
use kwavers_core::constants::tissue_acoustics::{
    DENSITY_BLOOD, DENSITY_BRAIN, DENSITY_CARTILAGE, DENSITY_FAT, DENSITY_KIDNEY, DENSITY_LIVER,
    DENSITY_MUSCLE, SOUND_SPEED_BLOOD, SOUND_SPEED_BRAIN, SOUND_SPEED_CARTILAGE, SOUND_SPEED_FAT,
    SOUND_SPEED_KIDNEY, SOUND_SPEED_LIVER, SOUND_SPEED_MUSCLE,
};
use std::f64::consts::PI;

// ─── Water properties ─────────────────────────────────────────────────────────

/// Sound speed in water vs temperature using the Del Grosso–Mader polynomial.
///
/// ```text
/// c(T) = 1402.7 + 4.83·T − 0.048·T² + 1.47e-4·T³   [m/s]
/// ```
/// Valid for T ∈ [0, 100] °C.  Reproduces the Marczak (1997) reference to
/// < 1.1 m/s across the band and matches `SOUND_SPEED_WATER_37C` (1524 m/s)
/// to 0.85 m/s at body temperature; the earlier cubic term (2.48e-4) was a
/// transcription error that biased c(37 °C) high by ≈ 4.4 m/s.
///
/// # Reference
/// Del Grosso & Mader (1972), *J. Acoust. Soc. Am.* 52, 1442;
/// cross-checked against Marczak (1997), *J. Acoust. Soc. Am.* 102, 2776.
#[must_use]
pub fn water_sound_speed_temperature(t_celsius: &[f64]) -> Vec<f64> {
    t_celsius
        .iter()
        .map(|&t| 1402.7 + 4.83 * t - 0.048 * t * t + 1.47e-4 * t * t * t)
        .collect()
}

/// Water density vs temperature (simplified quadratic fit).
///
/// ```text
/// ρ(T) = 1000.0 − 0.003975·(T − 4.0)²   [kg/m³]
/// ```
/// The fit is anchored at the 4 °C density maximum. Its error against the
/// Kell (1975) table is ≲ 0.1 kg/m³ near 4 °C but grows quadratically
/// away from the anchor: ≈ 0.8 kg/m³ at 20 °C, ≈ 2.4 kg/m³ at 37 °C, and
/// ≈ 3.6 kg/m³ at 50 °C. (An earlier revision of this doc claimed
/// < 0.5 kg/m³ over the whole [0, 50] °C band; that bound holds only
/// near the anchor.)
///
/// # Reference
/// Kell (1975), *J. Chem. Eng. Data* 20, 97.
#[must_use]
pub fn water_density_temperature(t_celsius: &[f64]) -> Vec<f64> {
    t_celsius
        .iter()
        .map(|&t| {
            let dt = t - 4.0;
            1000.0 - 0.003975 * dt * dt
        })
        .collect()
}

// ─── Nonlinearity parameter ───────────────────────────────────────────────────

/// B/A nonlinearity parameter for common biological media.
///
/// Values from tabulated experimental data:
/// | Medium | B/A |
/// |---|---|
/// | water | 5.2 |
/// | blood | 6.1 |
/// | fat | 10.0 |
/// | liver | 7.6 |
/// | muscle | 7.4 |
/// | bone | 12.0 |
/// | brain | 6.8 |
/// | kidney | 7.8 |
/// | cartilage | 8.5 |
///
/// Returns 5.2 (water) for unknown tissue names.
///
/// # Reference
/// Hamilton & Blackstock (1998) *Nonlinear Acoustics*, App. B.
#[must_use]
pub fn ba_parameter(medium: &str) -> f64 {
    match medium {
        "water" => 5.2,
        "blood" => 6.1,
        "fat" => 10.0,
        "liver" => 7.6,
        "muscle" => 7.4,
        "bone" => 12.0,
        "brain" => 6.8,
        "kidney" => 7.8,
        "cartilage" => 8.5,
        _ => 5.2,
    }
}

// ─── Tissue absorption ────────────────────────────────────────────────────────

/// Power-law tissue absorption at multiple frequencies.
///
/// Uses tissue-specific (α₀, y) pairs from the duck database:
/// ```text
/// α(f) = α₀ · f^y   [dB/cm],  f in MHz
/// ```
///
/// | Tissue | α₀ [dB/(cm·MHz^y)] | y |
/// |---|---|---|
/// | water | 0.002 | 2.0 |
/// | liver | 0.5 | 1.05 |
/// | muscle | 0.57 | 1.0 |
/// | fat | 0.48 | 1.0 |
/// | skull | 13.0 | 1.2 |
/// | blood | 0.14 | 1.21 |
/// | brain | 0.43 | 1.3 |
/// | kidney | 1.0 | 1.0 |
/// | cartilage | 2.0 | 1.5 |
///
/// # Reference
/// Duck (1990) *Physical Properties of Tissue*, Academic Press.
#[must_use]
pub fn tissue_absorption_db_cm(f_mhz: &[f64], tissue: &str) -> Vec<f64> {
    let (alpha0, y) = tissue_absorption_params(tissue);
    f_mhz.iter().map(|&f| alpha0 * f.powf(y)).collect()
}

// ─── Kramers–Kronig dispersion ────────────────────────────────────────────────

/// Sound speed dispersion from Kramers–Kronig relations for power-law media.
///
/// Szabo's causal power-law model writes the attenuation against angular
/// frequency, `α(ω) = α₀′·ω^y`, where `α₀′ = alpha0_np_m_hzy / (2π)^y` is
/// the per-(rad/s)^y prefactor corresponding to this function's
/// per-Hz^y `alpha0_np_m_hzy`. The Kramers–Kronig-consistent dispersion
/// is then, for `y ≠ 1`,
///
/// ```text
/// 1/c(ω) = 1/c_ref + α₀′·tan(πy/2)·(ω^(y−1) − ω_ref^(y−1))
/// ```
///
/// and in the `y → 1` limit (where `tan(πy/2)` diverges and the power
/// difference vanishes, the product tending to a logarithm),
///
/// ```text
/// 1/c(ω) = 1/c_ref − (2/π)·α₀′·ln(ω/ω_ref)   (y = 1)
/// ```
///
/// On both branches `c` increases with frequency, `c(ω_ref) = c_ref`
/// exactly, and the `y ≠ 1` branch is continuous into the logarithmic
/// branch as `y → 1` from either side. The logarithmic branch is used
/// for `|y − 1| < 1e-6`.
///
/// # Arguments
/// * `f_hz` – frequencies `Hz`
/// * `alpha0_np_m_hzy` – attenuation prefactor [Np/m/Hz^y]
/// * `y` – power-law exponent
/// * `f_ref_hz` – reference frequency at which c = c_ref `Hz`
/// * `c_ref` – sound speed at reference frequency [m/s]
///
/// # Reference
/// Szabo (1994), *J. Acoust. Soc. Am.* 96, 491;
/// Szabo & Wu (2000), *J. Acoust. Soc. Am.* 107, 2437.
#[must_use]
pub fn kramers_kronig_sound_speed(
    f_hz: &[f64],
    alpha0_np_m_hzy: f64,
    y: f64,
    f_ref_hz: f64,
    c_ref: f64,
) -> Vec<f64> {
    let two_pi = 2.0 * PI;
    // Per-(rad/s)^y prefactor of α(ω) = α₀′·ω^y.
    let alpha0_rad = alpha0_np_m_hzy / two_pi.powf(y);
    let omega_ref = two_pi * f_ref_hz;
    if (y - 1.0).abs() < 1e-6 {
        // y = 1 limit: logarithmic dispersion (not zero — the previous
        // implementation returned c_ref unchanged here).
        return f_hz
            .iter()
            .map(|&f| {
                let omega = two_pi * f;
                let inv_c = 1.0 / c_ref - (2.0 / PI) * alpha0_rad * (omega / omega_ref).ln();
                1.0 / inv_c
            })
            .collect();
    }
    let tan_term = (PI * y / 2.0).tan();
    let omega_ref_pow = omega_ref.powf(y - 1.0);
    f_hz.iter()
        .map(|&f| {
            let omega = two_pi * f;
            let inv_c = 1.0 / c_ref + alpha0_rad * tan_term * (omega.powf(y - 1.0) - omega_ref_pow);
            1.0 / inv_c
        })
        .collect()
}

// ─── Tissue property database ─────────────────────────────────────────────────

/// Return canonical acoustic and nonlinear tissue properties.
///
/// Returns `(c [m/s], ρ [kg/m³], α₀ [dB/cm/MHz^y], y, B/A)`.
///
/// Sources: Duck (1990) and Szabo (2014) *Diagnostic Ultrasound Imaging*.
#[must_use]
pub fn tissue_properties(tissue: &str) -> (f64, f64, f64, f64, f64) {
    // (c [m/s], rho [kg/m3], alpha0 [dB/cm/MHz^y], y, B/A)
    match tissue {
        "water" => (SOUND_SPEED_WATER, DENSITY_WATER, 0.002, 2.0, 5.2),
        "liver" => (SOUND_SPEED_LIVER, DENSITY_LIVER, 0.5, 1.05, 7.6),
        "muscle" => (SOUND_SPEED_MUSCLE, DENSITY_MUSCLE, 0.57, 1.0, 7.4),
        "fat" => (SOUND_SPEED_FAT, DENSITY_FAT, 0.48, 1.0, 10.0),
        "skull" => (
            SOUND_SPEED_SKULL.into_base(),
            BONE_DENSITY.into_base(),
            13.0,
            1.2,
            12.0,
        ),
        "blood" => (SOUND_SPEED_BLOOD, DENSITY_BLOOD, 0.14, 1.21, 6.1),
        "brain" => (SOUND_SPEED_BRAIN, DENSITY_BRAIN, 0.43, 1.3, 6.8),
        "kidney" => (SOUND_SPEED_KIDNEY, DENSITY_KIDNEY, 1.0, 1.0, 7.8),
        "cartilage" => (SOUND_SPEED_CARTILAGE, DENSITY_CARTILAGE, 2.0, 1.5, 8.5),
        _ => (SOUND_SPEED_TISSUE, DENSITY_TISSUE, 0.5, 1.0, 6.0),
    }
}

// ─── Internal helpers ─────────────────────────────────────────────────────────

fn tissue_absorption_params(tissue: &str) -> (f64, f64) {
    match tissue {
        "water" => (0.002, 2.0),
        "liver" => (0.5, 1.05),
        "muscle" => (0.57, 1.0),
        "fat" => (0.48, 1.0),
        "skull" => (13.0, 1.2),
        "blood" => (0.14, 1.21),
        "brain" => (0.43, 1.3),
        "kidney" => (1.0, 1.0),
        "cartilage" => (2.0, 1.5),
        _ => (0.5, 1.0),
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::DENSITY_WATER_NOMINAL;

    #[test]
    fn water_speed_at_20c() {
        let c = water_sound_speed_temperature(&[20.0]);
        // Del Grosso value at 20°C ≈ 1482.4 m/s
        assert!((c[0] - 1482.4).abs() < 5.0, "c={}", c[0]);
    }

    #[test]
    fn water_density_at_4c_is_max() {
        let rho4 = water_density_temperature(&[4.0]);
        let rho10 = water_density_temperature(&[10.0]);
        assert!(rho4[0] > rho10[0]);
        assert!((rho4[0] - DENSITY_WATER_NOMINAL).abs() < 0.5);
    }

    #[test]
    fn ba_water_known() {
        assert!((ba_parameter("water") - 5.2).abs() < 1e-10);
    }

    #[test]
    fn tissue_absorption_monotone_liver() {
        let f: Vec<f64> = vec![1.0, 2.0, 5.0];
        let a = tissue_absorption_db_cm(&f, "liver");
        assert!(a[0] < a[1] && a[1] < a[2]);
    }

    #[test]
    fn tissue_properties_water_sound_speed() {
        let (c, _, _, _, _) = tissue_properties("water");
        assert!((c - SOUND_SPEED_WATER).abs() < 1.0);
    }

    /// Convert a Duck-table α₀ in dB/(cm·MHz^y) to the function's
    /// Np/m/Hz^y prefactor: ×100 (cm→m), ×ln(10)/20 (dB→Np), ÷(1 MHz)^y.
    fn alpha0_db_cm_to_np_m_hzy(alpha0_db_cm: f64, y: f64) -> f64 {
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        alpha0_db_cm * 100.0 * (10f64.ln() / 20.0) / MHZ_TO_HZ.powf(y)
    }

    /// Cartilage (α₀ = 2.0 dB/(cm·MHz^1.5), y = 1.5 from the crate table;
    /// c_ref = 1540 m/s at f_ref = 1 MHz) against the exact Szabo form.
    /// The pre-fix implementation returned 1532.8 / 1518.5 m/s here —
    /// wrong sign and ≈2× magnitude.
    #[test]
    fn kk_cartilage_dispersion_matches_szabo_values() {
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        let alpha0 = alpha0_db_cm_to_np_m_hzy(2.0, 1.5);
        let f = vec![2.0 * MHZ_TO_HZ, 5.0 * MHZ_TO_HZ];
        let c = kramers_kronig_sound_speed(&f, alpha0, 1.5, MHZ_TO_HZ, SOUND_SPEED_TISSUE);
        assert!(
            (c[0] - 1543.61).abs() < 0.5,
            "c(2 MHz) = {} should be ≈ 1543.61",
            c[0]
        );
        assert!(
            (c[1] - 1550.82).abs() < 0.5,
            "c(5 MHz) = {} should be ≈ 1550.82",
            c[1]
        );
    }

    #[test]
    fn kk_zero_shift_at_reference_frequency() {
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        // General branch (y = 1.5).
        let alpha0 = alpha0_db_cm_to_np_m_hzy(2.0, 1.5);
        let c =
            kramers_kronig_sound_speed(&[MHZ_TO_HZ], alpha0, 1.5, MHZ_TO_HZ, SOUND_SPEED_TISSUE);
        assert!((c[0] - SOUND_SPEED_TISSUE).abs() < 1e-9);
        // Logarithmic branch (y = 1): ln(1) = 0 at f = f_ref.
        let alpha0 = alpha0_db_cm_to_np_m_hzy(0.57, 1.0);
        let c =
            kramers_kronig_sound_speed(&[MHZ_TO_HZ], alpha0, 1.0, MHZ_TO_HZ, SOUND_SPEED_TISSUE);
        assert!((c[0] - SOUND_SPEED_TISSUE).abs() < 1e-9);
    }

    #[test]
    fn kk_shift_sign_flips_across_reference_and_monotone() {
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        let alpha0 = alpha0_db_cm_to_np_m_hzy(2.0, 1.5);
        let f = vec![0.5 * MHZ_TO_HZ, MHZ_TO_HZ, 2.0 * MHZ_TO_HZ, 5.0 * MHZ_TO_HZ];
        let c = kramers_kronig_sound_speed(&f, alpha0, 1.5, MHZ_TO_HZ, SOUND_SPEED_TISSUE);
        assert!(
            c[0] < SOUND_SPEED_TISSUE,
            "below f_ref c must drop: {}",
            c[0]
        );
        assert!(
            c[2] > SOUND_SPEED_TISSUE,
            "above f_ref c must rise: {}",
            c[2]
        );
        assert!(
            c[0] < c[1] && c[1] < c[2] && c[2] < c[3],
            "c must increase monotonically with f: {c:?}"
        );
    }

    /// At y = 1 the KK limit is logarithmic, not zero dispersion (the
    /// previous test at this spot asserted the defective zero-dispersion
    /// behavior). Muscle (α₀ = 0.57 dB/(cm·MHz), y = 1.0) against the
    /// log form: 1541.09 m/s at 2 MHz, 1542.54 m/s at 5 MHz.
    #[test]
    fn kk_y1_logarithmic_dispersion() {
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        let alpha0 = alpha0_db_cm_to_np_m_hzy(0.57, 1.0);
        let f = vec![2.0 * MHZ_TO_HZ, 5.0 * MHZ_TO_HZ];
        let c = kramers_kronig_sound_speed(&f, alpha0, 1.0, MHZ_TO_HZ, SOUND_SPEED_TISSUE);
        assert!(
            (c[0] - 1541.09).abs() < 0.25,
            "c(2 MHz) = {} should be ≈ 1541.09",
            c[0]
        );
        assert!(
            (c[1] - 1542.54).abs() < 0.25,
            "c(5 MHz) = {} should be ≈ 1542.54",
            c[1]
        );
    }

    /// The general branch must approach the y = 1 logarithmic value as
    /// y → 1 from both sides (muscle α₀ held fixed numerically).
    #[test]
    fn kk_y1_continuity_from_both_sides() {
        use kwavers_core::constants::numerical::MHZ_TO_HZ;
        let alpha0 = alpha0_db_cm_to_np_m_hzy(0.57, 1.0);
        let f = [2.0 * MHZ_TO_HZ];
        let at_one = kramers_kronig_sound_speed(&f, alpha0, 1.0, MHZ_TO_HZ, SOUND_SPEED_TISSUE)[0];
        for y in [1.0 - 1e-3, 1.0 + 1e-3] {
            let c = kramers_kronig_sound_speed(&f, alpha0, y, MHZ_TO_HZ, SOUND_SPEED_TISSUE)[0];
            assert!(
                (c - at_one).abs() < 0.05,
                "y = {y}: c = {c} should approach the y=1 value {at_one}"
            );
        }
    }
}
