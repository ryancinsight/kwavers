//! Fundamental physical constants: simulation defaults, water properties,
//! universal physics, and elastic/optical invariants.
//!
//! Tissue-specific acoustic properties → [`super::tissue_acoustics`].
//! CT Hounsfield-unit thresholds → [`super::ct_acoustics`].
//! Both are re-exported at the flat [`super`] level via `mod.rs`.

// ── Simulation defaults ───────────────────────────────────────────────────────

/// Speed of sound in water at 20°C (m/s) — k-Wave simulation default.
///
/// Value: 1500.0 m/s — the standard nominal reference used in k-Wave and most
/// ultrasound simulation/beamforming literature.
/// Note: the physically precise value at 20°C is 1482 m/s (see `SOUND_SPEED_WATER`).
/// Reference: Treeby & Cox (2010), k-Wave Toolbox default; Duck (1990).
pub const SOUND_SPEED_WATER_SIM: f64 = 1500.0;

/// Speed of sound in water at 20°C (m/s) — physically precise value.
///
/// Value: 1482.0 m/s at 20°C, 1 atm.
/// Reference: National Physical Laboratory acoustic properties database.
pub const SOUND_SPEED_WATER: f64 = 1482.0;

/// Speed of sound in soft tissue (m/s) — generic simulation default.
pub const SOUND_SPEED_TISSUE: f64 = 1540.0;

/// Speed of sound in air at 20°C (m/s).
pub const SOUND_SPEED_AIR: f64 = 343.0;

/// Density of soft tissue (kg/m³) — generic simulation default.
pub const DENSITY_TISSUE: f64 = 1050.0;

// ── Water properties ──────────────────────────────────────────────────────────

/// Density of water at 20°C (kg/m³).
///
/// Value: 998.2 kg/m³ (precise value). Reference: NIST Chemistry WebBook.
pub const DENSITY_WATER: f64 = 998.2;

/// Nominal density of water (kg/m³) — round-number simulation default.
///
/// Value: 1000.0 kg/m³. Use `DENSITY_WATER = 998.2 kg/m³` when physical
/// precision is needed. Reference: k-Wave toolbox default; Duck (1990).
pub const DENSITY_WATER_NOMINAL: f64 = 1000.0;

/// Speed of sound in water at 37°C / body temperature (m/s).
///
/// Value: 1524.0 m/s. Reference: Del Grosso VA, Mader CW (1972).
/// J. Acoust. Soc. Am. **52**(5):1442–1446; Duck FA (1990) Table 2.1.
pub const SOUND_SPEED_WATER_37C: f64 = 1524.0;

/// Density of water at 37°C (kg/m³).
///
/// Value: 993.3 kg/m³. Reference: NIST Chemistry WebBook SRD 69.
pub const DENSITY_WATER_37C: f64 = 993.3;

/// Speed of sound in water at 20°C (m/s) — alias for `SOUND_SPEED_WATER`.
pub const C_WATER: f64 = SOUND_SPEED_WATER;

/// Bulk modulus of water at 20°C (Pa).
///
/// K = ρ·c² ≈ 998.2 × 1482² ≈ 2.19 GPa.
pub const BULK_MODULUS_WATER: f64 = 2.19e9;

/// Tait equation B-coefficient for water (Pa).
///
/// Used in the Tait EOS: p + B = (p₀ + B)·(ρ/ρ₀)^n.
/// Reference: Fujikawa & Akamatsu (1980).
pub const WATER_TAIT_B: f64 = 3.046e8;

/// Tait equation exponent for water (dimensionless).
///
/// Used in the Tait EOS: p + B = (p₀ + B)·(ρ/ρ₀)^n.
/// Reference: Fujikawa & Akamatsu (1980).
pub const WATER_TAIT_N: f64 = 7.15;

/// Nominal acoustic impedance of water / water-like tissue (Pa·s/m = Rayl).
///
/// Z = ρ·c = DENSITY_WATER_NOMINAL × SOUND_SPEED_WATER_SIM = 1.5 MRayl.
///
/// Reference: Duck FA (1990); k-Wave defaults.
pub const ACOUSTIC_IMPEDANCE_WATER_NOMINAL: f64 = DENSITY_WATER_NOMINAL * SOUND_SPEED_WATER_SIM;

/// Nominal acoustic impedance of soft tissue [Pa·s/m = Rayl].
///
/// Z_tissue = ρ_tissue · c_tissue = 1050 kg/m³ × 1540 m/s = 1.617 MRayl.
///
/// Used for in-situ intensity calculations at a tissue target:
///   I_SPPA = p_peak² / (2 · Z_tissue)
/// per Nyborg (1988) Phys. Med. Biol. 33(7):785, Eq. 4.
/// IEC 62127-1:2013 uses ρ=1060, c=1540 giving 1.632 MRayl; the difference is <1%.
pub const ACOUSTIC_IMPEDANCE_TISSUE_NOMINAL: f64 = DENSITY_TISSUE * SOUND_SPEED_TISSUE;

/// Default acoustic absorption prefactor of soft tissue [dB/(cm·MHz^y)].
///
/// Value: 0.5 — the prefactor α₀ of the power law α(f) = α₀·f^y, numerically
/// the attenuation at 1 MHz; the units carry the exponent of the pairing
/// power law (y = 1.1 for generic soft tissue, see
/// `SOFT_TISSUE_ABSORPTION_POWER_Y`). Mid-range for generic soft tissue.
/// Reference: Duck, F.A. (1990) Table 4.1.
pub const ACOUSTIC_ABSORPTION_TISSUE: f64 = 0.5; // dB/(cm·MHz^y)

// ── Universal physical constants (SSOT: aequitas::systems::si::constants) ─────
//
// Kept as raw `f64` wrappers pending the typed-constant migration across
// downstream callers (ryancinsight/aequitas#249, ryancinsight/aequitas#258).

/// Standard atmospheric pressure (Pa).
pub const ATMOSPHERIC_PRESSURE: f64 =
    *aequitas::systems::si::constants::STANDARD_ATMOSPHERIC_PRESSURE.as_base();

// Water vapor pressure lives in `constants::cavitation::VAPOR_PRESSURE_WATER`
// (single source of truth); the former `VAPOR_PRESSURE_WATER_20C` duplicate here
// was unused and has been removed.

/// Gravitational acceleration (m/s²).
pub const GRAVITY: f64 = *aequitas::systems::si::constants::STANDARD_GRAVITY.as_base();

/// Universal molar gas constant (J/(mol·K)). Exact SI 2019 product `N_A · k_B`
/// rounded once to binary64 via `aequitas`.
pub const GAS_CONSTANT: f64 = *aequitas::systems::si::constants::MOLAR_GAS_CONSTANT.as_base();

/// Avogadro's number (1/mol).
pub const AVOGADRO: f64 = *aequitas::systems::si::constants::AVOGADRO_CONSTANT.as_base();

/// Boltzmann constant (J/K).
pub const BOLTZMANN: f64 = *aequitas::systems::si::constants::BOLTZMANN_CONSTANT.as_base();

/// Planck constant (J·s). Exact defined value since the 2019 SI redefinition.
pub const PLANCK: f64 = *aequitas::systems::si::constants::PLANCK_CONSTANT.as_base();

/// Reduced Planck constant ℏ = h / (2π) (J·s).
pub const REDUCED_PLANCK: f64 =
    *aequitas::systems::si::constants::REDUCED_PLANCK_CONSTANT.as_base();

/// Speed of light in vacuum (m/s).
pub const SPEED_OF_LIGHT: f64 = *aequitas::systems::si::constants::SPEED_OF_LIGHT.as_base();

/// Stefan-Boltzmann constant (W/(m²·K⁴)).
pub const STEFAN_BOLTZMANN: f64 =
    *aequitas::systems::si::constants::STEFAN_BOLTZMANN_CONSTANT.as_base();

/// Elementary charge (C).
pub const ELEMENTARY_CHARGE: f64 = *aequitas::systems::si::constants::ELEMENTARY_CHARGE.as_base();

/// Vacuum permittivity (F/m). CODATA 2022 central value via `aequitas`.
pub const VACUUM_PERMITTIVITY: f64 =
    *aequitas::systems::si::constants::VACUUM_PERMITTIVITY.as_base();

/// Vacuum permeability (H/m). CODATA 2022 central value via `aequitas`.
pub const VACUUM_PERMEABILITY: f64 =
    *aequitas::systems::si::constants::VACUUM_PERMEABILITY.as_base();

/// Vacuum impedance Z₀ = √(μ₀ / ε₀) (Ω). CODATA 2022 central value via `aequitas`.
pub const VACUUM_IMPEDANCE: f64 = *aequitas::systems::si::constants::VACUUM_IMPEDANCE.as_base();

/// Electron invariant mass (kg). CODATA 2022 central value via `aequitas`.
pub const ELECTRON_MASS: f64 = *aequitas::systems::si::constants::ELECTRON_MASS.as_base();

// ── Elastic / structural constants ────────────────────────────────────────────

/// Bond transformation factor for anisotropic elastic media.
pub const BOND_TRANSFORM_FACTOR: f64 = 2.0;

/// Lamé-to-stiffness conversion factor.
pub const LAME_TO_STIFFNESS_FACTOR: f64 = 2.0;

/// Symmetry tolerance for elastic tensor checks.
pub const SYMMETRY_TOLERANCE: f64 = 1e-6;

// ── Optical tissue constants (near-infrared, 750–900 nm) ─────────────────────

/// Optical absorption coefficient of soft tissue in the NIR (750–900 nm) [m⁻¹].
///
/// Reference: Jacques, S.L. (2013). Phys. Med. Biol. 58(11), R37–R61.
pub const OPTICAL_ABSORPTION_TISSUE_NIR: f64 = 10.0; // m⁻¹

/// Reduced scattering coefficient of soft tissue in the NIR (750–900 nm) [m⁻¹].
///
/// Reference: Jacques, S.L. (2013). Phys. Med. Biol. 58(11), R37–R61.
pub const REDUCED_SCATTERING_TISSUE_NIR: f64 = 1000.0; // m⁻¹

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::constants as si;

    #[test]
    fn universal_constants_match_aequitas_ssot() {
        assert_eq!(
            ATMOSPHERIC_PRESSURE.to_bits(),
            si::STANDARD_ATMOSPHERIC_PRESSURE.as_base().to_bits()
        );
        assert_eq!(GRAVITY.to_bits(), si::STANDARD_GRAVITY.as_base().to_bits());
        assert_eq!(
            GAS_CONSTANT.to_bits(),
            si::MOLAR_GAS_CONSTANT.as_base().to_bits()
        );
        assert_eq!(
            AVOGADRO.to_bits(),
            si::AVOGADRO_CONSTANT.as_base().to_bits()
        );
        assert_eq!(
            BOLTZMANN.to_bits(),
            si::BOLTZMANN_CONSTANT.as_base().to_bits()
        );
        assert_eq!(PLANCK.to_bits(), si::PLANCK_CONSTANT.as_base().to_bits());
        assert_eq!(
            REDUCED_PLANCK.to_bits(),
            si::REDUCED_PLANCK_CONSTANT.as_base().to_bits()
        );
        assert_eq!(
            SPEED_OF_LIGHT.to_bits(),
            si::SPEED_OF_LIGHT.as_base().to_bits()
        );
        assert_eq!(
            STEFAN_BOLTZMANN.to_bits(),
            si::STEFAN_BOLTZMANN_CONSTANT.as_base().to_bits()
        );
        assert_eq!(
            ELEMENTARY_CHARGE.to_bits(),
            si::ELEMENTARY_CHARGE.as_base().to_bits()
        );
        assert_eq!(
            VACUUM_PERMITTIVITY.to_bits(),
            si::VACUUM_PERMITTIVITY.as_base().to_bits()
        );
        assert_eq!(
            VACUUM_PERMEABILITY.to_bits(),
            si::VACUUM_PERMEABILITY.as_base().to_bits()
        );
        assert_eq!(
            VACUUM_IMPEDANCE.to_bits(),
            si::VACUUM_IMPEDANCE.as_base().to_bits()
        );
        assert_eq!(
            ELECTRON_MASS.to_bits(),
            si::ELECTRON_MASS.as_base().to_bits()
        );
    }
}
