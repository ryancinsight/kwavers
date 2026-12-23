//! Tissue property catalogs
//!
//! Provides standardized tissue property definitions based on:
//! - Duck (1990) - Physical Properties of Tissues and Equivalent Systems for Ultrasound and Elastography
//! - IEC 61161:2013 - Ultrasound equipment safety standard
//! - FDA guidance on ultrasound safety
//!
//! Temperature: 37°C (body temperature)
//! Pressure: 1 atm unless otherwise noted

use super::material::AcousticMaterialProperties;
use kwavers_core::constants::acoustic_parameters::VISCOSITY_PARENCHYMAL_TISSUE;
use kwavers_core::constants::cavitation::VISCOSITY_WATER;
use kwavers_core::constants::fundamental::{
    ACOUSTIC_ABSORPTION_TISSUE, ATMOSPHERIC_PRESSURE, DENSITY_TISSUE, DENSITY_WATER,
    SOUND_SPEED_WATER,
};
use kwavers_core::constants::optical::{
    REFRACTIVE_INDEX_BIOLOGICAL_FLUID, REFRACTIVE_INDEX_BRAIN_TISSUE,
    REFRACTIVE_INDEX_SOFT_TISSUE_NIR, REFRACTIVE_INDEX_WATER,
};
use kwavers_core::constants::thermodynamic::{
    BODY_TEMPERATURE_C, ROOM_TEMPERATURE_C, SPECIFIC_HEAT_WATER, THERMAL_CONDUCTIVITY_WATER,
};
use kwavers_core::constants::tissue_acoustics::{
    ACOUSTIC_ABSORPTION_BLOOD, ACOUSTIC_ABSORPTION_BRAIN_GRAY, ACOUSTIC_ABSORPTION_BRAIN_WHITE,
    ACOUSTIC_ABSORPTION_FAT, ACOUSTIC_ABSORPTION_LIVER, ACOUSTIC_ABSORPTION_MUSCLE,
    ACOUSTIC_ABSORPTION_SKULL_DEFAULT, B_OVER_A_BLOOD, B_OVER_A_BONE, B_OVER_A_BRAIN, B_OVER_A_CSF,
    B_OVER_A_FAT, B_OVER_A_KIDNEY, B_OVER_A_LIVER, B_OVER_A_MUSCLE, B_OVER_A_WATER, DENSITY_BLOOD,
    DENSITY_BRAIN, DENSITY_CSF, DENSITY_FAT, DENSITY_KIDNEY_MEDULLA, DENSITY_LIVER, DENSITY_MUSCLE,
    SOUND_SPEED_BLOOD, SOUND_SPEED_BRAIN, SOUND_SPEED_BRAIN_GRAY_MATTER, SOUND_SPEED_CSF,
    SOUND_SPEED_FAT, SOUND_SPEED_KIDNEY, SOUND_SPEED_KIDNEY_MEDULLA, SOUND_SPEED_LIVER,
    SOUND_SPEED_MUSCLE, SOUND_SPEED_SKULL_DEFAULT, WATER_ABSORPTION_ALPHA_0_DB_CM_MHZ2,
};
use kwavers_core::constants::tissue_thermal::{
    SPECIFIC_HEAT_BLOOD, SPECIFIC_HEAT_BRAIN_GRAY, SPECIFIC_HEAT_BRAIN_WHITE, SPECIFIC_HEAT_CSF,
    SPECIFIC_HEAT_FAT, SPECIFIC_HEAT_LIVER, SPECIFIC_HEAT_MUSCLE, SPECIFIC_HEAT_SKULL,
    SPECIFIC_HEAT_TISSUE, THERMAL_CONDUCTIVITY_BLOOD, THERMAL_CONDUCTIVITY_BRAIN,
    THERMAL_CONDUCTIVITY_BRAIN_GRAY, THERMAL_CONDUCTIVITY_CSF, THERMAL_CONDUCTIVITY_FAT,
    THERMAL_CONDUCTIVITY_KIDNEY, THERMAL_CONDUCTIVITY_LIVER, THERMAL_CONDUCTIVITY_MUSCLE,
    THERMAL_CONDUCTIVITY_SKULL, THERMAL_DIFFUSIVITY_WATER,
};

/// Tissue material properties type alias
pub type TissueProperties = AcousticMaterialProperties;

// ============================================================================
// Reference Medium
// ============================================================================

/// Water (reference medium)
/// Temperature: 20°C (for comparison with literature)
pub const WATER: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_WATER,
    density: DENSITY_WATER,
    // Z = ρ·c = DENSITY_WATER × SOUND_SPEED_WATER = 998.2 × 1482.0 = 1 479 332.4 Pa·s/m
    // Derived from canonical constants (SSOT); do not hardcode.
    impedance: DENSITY_WATER * SOUND_SPEED_WATER,
    absorption_coefficient: WATER_ABSORPTION_ALPHA_0_DB_CM_MHZ2, // 0.002 dB/(cm·MHz²) — Duck (1990)
    absorption_exponent: 2.0,
    nonlinearity_parameter: B_OVER_A_WATER, // 5.2 at 20°C (Duck 1990 Table 4.16)
    shear_viscosity: VISCOSITY_WATER,
    bulk_viscosity: 0.0,
    specific_heat: SPECIFIC_HEAT_WATER,
    thermal_conductivity: THERMAL_CONDUCTIVITY_WATER,
    thermal_diffusivity: THERMAL_DIFFUSIVITY_WATER,
    perfusion_rate: 0.0,
    arterial_temperature: ROOM_TEMPERATURE_C,
    metabolic_heat: 0.0,
    optical_absorption: 0.0,
    optical_scattering: 0.0,
    refractive_index: REFRACTIVE_INDEX_WATER,
    reference_temperature: ROOM_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

// ============================================================================
// Brain Tissue (Transcranial Ultrasound)
// ============================================================================

/// Brain white matter (37°C)
/// Source: Duck (1990), Table 3.3
/// Z = ρ·c = 1040 × 1546 = 1 607 840 Pa·s/m
pub const BRAIN_WHITE_MATTER: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_BRAIN,
    density: DENSITY_BRAIN,
    impedance: 1_607_840.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_BRAIN_WHITE, // 0.6 dB/(cm·MHz) — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_BRAIN, // 6.55 (Duck 1990 Table 4.16)
    shear_viscosity: VISCOSITY_PARENCHYMAL_TISSUE,
    bulk_viscosity: 5e-3,
    specific_heat: SPECIFIC_HEAT_BRAIN_WHITE,
    thermal_conductivity: THERMAL_CONDUCTIVITY_BRAIN,
    // α = k/(ρ·cp) = 0.50 / (1040 × 3650) = 1.317e-7 m²/s
    thermal_diffusivity: 1.317e-7,
    perfusion_rate: 25.0, // mL/100g/min (IT'IS v4.0 white matter)
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 5.0,       // W/kg (IT'IS v4.0 white matter)
    optical_absorption: 2.0,   // 1/m (near-IR)
    optical_scattering: 100.0, // 1/m
    refractive_index: REFRACTIVE_INDEX_BRAIN_TISSUE,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

/// Brain gray matter (37°C)
/// Source: Duck (1990), Table 3.3
pub const BRAIN_GRAY_MATTER: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_BRAIN_GRAY_MATTER, // 1545.0 m/s — Duck (1990) Table 4.6
    density: DENSITY_TISSUE,
    // Z = ρ·c = DENSITY_TISSUE × SOUND_SPEED_BRAIN_GRAY_MATTER = 1050 × 1545 = 1 622 250
    impedance: 1622250.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_BRAIN_GRAY, // 0.7 dB/(cm·MHz) — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_BRAIN, // 6.55 (Duck 1990 Table 4.16 brain mean)
    shear_viscosity: 2.2e-3,
    bulk_viscosity: 5.2e-3,
    specific_heat: SPECIFIC_HEAT_BRAIN_GRAY,
    thermal_conductivity: THERMAL_CONDUCTIVITY_BRAIN_GRAY,
    // α = k/(ρ·cp) = 0.52 / (1050 × 3680) = 1.346e-7 m²/s
    thermal_diffusivity: 1.346e-7,
    perfusion_rate: 70.0, // mL/100g/min (IT'IS v4.0 cortical gray matter ~67–76)
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 11.0, // W/kg (IT'IS v4.0 gray matter ~11.4)
    optical_absorption: 2.5,
    optical_scattering: 110.0,
    refractive_index: REFRACTIVE_INDEX_BRAIN_TISSUE,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

/// Skull (bone) - High impedance mismatch
///
/// Audited homogeneous skull set (kwavers #1727): the default property set
/// compiled by Kosciessa et al. (2026), "Impact of acoustic property
/// uncertainty on transcranial ultrasound simulation"
/// (bioRxiv 10.64898/2026.10.30.763065) — c = 2800 m/s (compiled range
/// 2257–2822), ρ = 1850 kg/m³ (1178–1908), α = 13.3 dB/(cm·MHz) (6.9–24.4,
/// y = 1), Cp = 1793 J/(kg·K) (1313–2626). The pre-audit preset (4080 m/s,
/// 3.0 dB/(cm·MHz), Cp = 1313) sat outside the compiled range on each of
/// those values. Layer-specific cortical/trabecular values remain in
/// `bone_acoustics::reference` for the 3-layer model.
pub const SKULL: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_SKULL_DEFAULT, // 2800.0 m/s — Kosciessa et al. (2026) compiled default
    density: 1850.0,                        // kg/m³ — Kosciessa et al. (2026) compiled default
    // Z = ρ·c = 1850 × 2800 = 5 180 000 Pa·s/m
    impedance: 5180000.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_SKULL_DEFAULT, // 13.3 dB/(cm·MHz) — Kosciessa et al. (2026)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_BONE, // 8.0 (Duck 1990 Table 4.16)
    shear_viscosity: 5e-3,
    bulk_viscosity: 1e-2,
    specific_heat: SPECIFIC_HEAT_SKULL, // 1793 J/(kg·K) — Kosciessa et al. (2026) compiled default
    thermal_conductivity: THERMAL_CONDUCTIVITY_SKULL,
    // α = k/(ρ·cp) = 0.40 / (1850 × 1793) = 1.206e-7 m²/s
    thermal_diffusivity: 1.206e-7,
    perfusion_rate: 5.0, // Much lower perfusion in bone
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 0.1, // Lower metabolic rate
    optical_absorption: 5.0,
    optical_scattering: 200.0,
    refractive_index: 1.65,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

// ============================================================================
// Liver Tissue
// ============================================================================

/// Liver (hepatic tissue) (37°C)
/// Source: Duck (1990), Table 3.3; Table 4.6: c=1578 m/s, ρ=1060 kg/m³
/// Z = ρ·c = 1060 × 1578 = 1 672 680 Pa·s/m
pub const LIVER: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_LIVER,
    density: DENSITY_LIVER,
    impedance: 1_672_680.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_LIVER, // 0.5 dB/(cm·MHz) — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_LIVER, // 6.75 (Duck 1990 Table 4.16 mean)
    shear_viscosity: VISCOSITY_PARENCHYMAL_TISSUE,
    bulk_viscosity: 5e-3,
    specific_heat: SPECIFIC_HEAT_LIVER,
    thermal_conductivity: THERMAL_CONDUCTIVITY_LIVER,
    // α = k/(ρ·cp) = 0.56 / (1060 × 3540) = 1.492e-7 m²/s
    thermal_diffusivity: 1.492e-7,
    perfusion_rate: 86.0, // mL/100g/min (IT'IS v4.0 liver)
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 9.9, // W/kg (IT'IS v4.0 liver)
    optical_absorption: 3.0,
    optical_scattering: 120.0,
    refractive_index: REFRACTIVE_INDEX_SOFT_TISSUE_NIR,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

// ============================================================================
// Kidney Tissue
// ============================================================================

/// Kidney cortex (37°C)
/// Source: Duck (1990), Table 3.3
pub const KIDNEY_CORTEX: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_KIDNEY,
    density: DENSITY_TISSUE,
    impedance: 1638000.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_TISSUE, // 0.5 dB/(cm·MHz) — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_KIDNEY, // 7.2 (Duck 1990 Table 4.16)
    shear_viscosity: VISCOSITY_PARENCHYMAL_TISSUE,
    bulk_viscosity: 5e-3,
    specific_heat: SPECIFIC_HEAT_TISSUE,
    thermal_conductivity: THERMAL_CONDUCTIVITY_KIDNEY,
    // α = k/(ρ·cp) = 0.50 / (1050 × 3600) = 1.323e-7 m²/s
    thermal_diffusivity: 1.323e-7,
    perfusion_rate: 380.0, // mL/100g/min (IT'IS v4.0 renal cortex)
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 18.0, // W/kg (IT'IS v4.0 renal cortex)
    optical_absorption: 2.5,
    optical_scattering: 110.0,
    refractive_index: REFRACTIVE_INDEX_BRAIN_TISSUE,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

/// Kidney medulla (37°C)
pub const KIDNEY_MEDULLA: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_KIDNEY_MEDULLA, // 1565.0 m/s — Duck (1990) Table 4.6
    density: DENSITY_KIDNEY_MEDULLA,         // 1055.0 kg/m³ — Duck (1990) Table 4.1
    // Z = ρ·c = DENSITY_KIDNEY_MEDULLA × SOUND_SPEED_KIDNEY_MEDULLA = 1055 × 1565 = 1 651 075
    impedance: 1_651_075.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_TISSUE, // 0.5 dB/(cm·MHz) — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_KIDNEY, // 7.2 (Duck 1990 Table 4.16)
    shear_viscosity: VISCOSITY_PARENCHYMAL_TISSUE,
    bulk_viscosity: 5e-3,
    specific_heat: SPECIFIC_HEAT_TISSUE,
    thermal_conductivity: THERMAL_CONDUCTIVITY_KIDNEY,
    // α = k/(ρ·cp) = 0.50 / (1055 × 3600) = 1.317e-7 m²/s
    thermal_diffusivity: 1.317e-7,
    perfusion_rate: 80.0, // mL/100g/min (IT'IS v4.0 renal medulla)
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 12.0, // W/kg (IT'IS v4.0 renal medulla)
    optical_absorption: 2.5,
    optical_scattering: 110.0,
    refractive_index: REFRACTIVE_INDEX_BRAIN_TISSUE,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

// ============================================================================
// Other Common Tissues
// ============================================================================

/// Blood (37°C)
/// Source: Duck (1990), Table 4.6: c=1584 m/s, ρ=1060 kg/m³
/// Z = ρ·c = 1060 × 1584 = 1 679 040 Pa·s/m
pub const BLOOD: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_BLOOD,
    density: DENSITY_BLOOD,
    impedance: 1_679_040.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_BLOOD, // 0.15 dB/(cm·MHz) — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_BLOOD, // 6.1 (Duck 1990 Table 4.16)
    shear_viscosity: 4e-3,
    bulk_viscosity: 0.0,
    specific_heat: SPECIFIC_HEAT_BLOOD,
    thermal_conductivity: THERMAL_CONDUCTIVITY_BLOOD,
    // α = k/(ρ·cp) = 0.52 / (1060 × 3617) = 1.356e-7 m²/s
    thermal_diffusivity: 1.356e-7,
    perfusion_rate: 0.0, // Blood IS the perfusion medium
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 0.0,
    optical_absorption: 100.0, // Blood strongly absorbs light
    optical_scattering: 500.0, // High scattering
    refractive_index: REFRACTIVE_INDEX_BIOLOGICAL_FLUID,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

/// Muscle (37°C)
/// Source: Duck (1990) Table 4.1/4.6; IT'IS Foundation v4.0
/// Z = ρ·c = 1090 × 1580 = 1 722 200 Pa·s/m
pub const MUSCLE: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_MUSCLE,
    density: DENSITY_MUSCLE,
    impedance: 1_722_200.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_MUSCLE, // 0.57 dB/(cm·MHz), longitudinal — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_MUSCLE, // 7.4 (Duck 1990 Table 4.16)
    shear_viscosity: VISCOSITY_PARENCHYMAL_TISSUE,
    bulk_viscosity: 5e-3,
    specific_heat: SPECIFIC_HEAT_MUSCLE,
    thermal_conductivity: THERMAL_CONDUCTIVITY_MUSCLE,
    // α = k/(ρ·cp) = 0.49 / (1090 × 3421) = 1.314e-7 m²/s
    thermal_diffusivity: 1.314e-7,
    perfusion_rate: 3.9, // mL/100g/min (IT'IS v4.0 resting skeletal muscle)
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 0.9, // W/kg (IT'IS v4.0 resting muscle)
    optical_absorption: 0.1,
    optical_scattering: 50.0,
    refractive_index: REFRACTIVE_INDEX_SOFT_TISSUE_NIR,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

/// Fat (adipose tissue) (37°C)
/// Source: Duck (1990) Table 4.1/4.6; Z = ρ·c = 928 × 1450 = 1 345 600 Pa·s/m
pub const FAT: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_FAT,
    density: DENSITY_FAT,
    impedance: 1_345_600.0,
    absorption_coefficient: ACOUSTIC_ABSORPTION_FAT, // 0.48 dB/(cm·MHz) — Duck (1990)
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_FAT, // 9.6 (Duck 1990 Table 4.16)
    shear_viscosity: VISCOSITY_PARENCHYMAL_TISSUE,
    bulk_viscosity: 5e-3,
    specific_heat: SPECIFIC_HEAT_FAT,
    thermal_conductivity: THERMAL_CONDUCTIVITY_FAT,
    // α = k/(ρ·cp) = 0.21 / (928 × 2348) = 9.637e-8 m²/s
    thermal_diffusivity: 9.637e-8,
    perfusion_rate: 2.8, // mL/100g/min (IT'IS v4.0 adipose tissue)
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 0.5,      // W/kg (IT'IS v4.0 adipose tissue)
    optical_absorption: 0.01, // Transparent
    optical_scattering: 10.0,
    refractive_index: 1.46,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

/// Cerebrospinal fluid (CSF) (37°C)
pub const CSF: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_CSF, // 1515.0 m/s — Duck (1990) Table 4.6 at 37°C
    density: DENSITY_CSF,         // 1007.0 kg/m³ — Duck (1990) Table 4.1
    // Z = ρ·c = DENSITY_CSF × SOUND_SPEED_CSF = 1007.0 × 1515.0 = 1 525 605 Pa·s/m
    impedance: 1_525_605.0,
    absorption_coefficient: 0.0,
    absorption_exponent: 1.0,
    nonlinearity_parameter: B_OVER_A_CSF,
    shear_viscosity: 0.7e-3,
    bulk_viscosity: 0.0,
    specific_heat: SPECIFIC_HEAT_CSF,
    thermal_conductivity: THERMAL_CONDUCTIVITY_CSF,
    // α = k/(ρ·cp) = 0.60 / (1007 × 3900) = 1.528e-7 m²/s
    thermal_diffusivity: 1.528e-7,
    perfusion_rate: 0.0, // Not perfused tissue
    arterial_temperature: BODY_TEMPERATURE_C,
    metabolic_heat: 0.0,
    optical_absorption: 0.0,
    optical_scattering: 0.0,
    refractive_index: 1.334,
    reference_temperature: BODY_TEMPERATURE_C,
    reference_pressure: ATMOSPHERIC_PRESSURE,
};

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::numerical::MHZ_TO_HZ;

    #[test]
    fn test_tissue_properties_valid() {
        for (tissue, name) in [
            (&WATER, "WATER"),
            (&BRAIN_WHITE_MATTER, "BRAIN_WHITE_MATTER"),
            (&SKULL, "SKULL"),
            (&LIVER, "LIVER"),
            (&BLOOD, "BLOOD"),
        ] {
            tissue
                .validate()
                .unwrap_or_else(|e| panic!("{name} validation failed: {e:?}"));
        }
    }

    #[test]
    fn test_impedance_calculation() {
        let expected_water = DENSITY_WATER * SOUND_SPEED_WATER;
        assert!((WATER.impedance - expected_water).abs() < 1.0);
    }

    #[test]
    fn skull_preset_matches_audited_set() {
        // Audited homogeneous skull set (kwavers #1727): the Kosciessa et al.
        // (2026) compiled defaults — c = 2800 m/s, rho = 1850 kg/m3,
        // alpha = 13.3 dB/(cm·MHz), Cp = 1793 J/(kg·K). The pre-audit preset
        // (4080 m/s, 3.0 dB/(cm·MHz), Cp = 1313) sat outside the compiled
        // literature range on every one of these values.
        assert_eq!(SKULL.sound_speed, SOUND_SPEED_SKULL_DEFAULT);
        assert_eq!(SKULL.sound_speed, 2800.0);
        assert_eq!(SKULL.density, 1850.0);
        assert_eq!(
            SKULL.absorption_coefficient,
            ACOUSTIC_ABSORPTION_SKULL_DEFAULT
        );
        assert_eq!(SKULL.absorption_coefficient, 13.3);
        assert_eq!(SKULL.specific_heat, SPECIFIC_HEAT_SKULL);
        assert_eq!(SKULL.specific_heat, 1793.0);
        assert_eq!(SKULL.impedance, SKULL.density * SKULL.sound_speed);
    }

    #[test]
    fn test_water_skull_reflection() {
        // Water-skull has high impedance mismatch
        let r = WATER.reflection_coefficient(&SKULL);
        assert!(r > 0.5); // More than 50% reflection
    }

    #[test]
    fn test_brain_tissue_difference() {
        // Gray matter should have different properties than white matter
        assert_ne!(
            BRAIN_GRAY_MATTER.sound_speed,
            BRAIN_WHITE_MATTER.sound_speed
        );
        const {
            assert!(BRAIN_GRAY_MATTER.perfusion_rate > BRAIN_WHITE_MATTER.perfusion_rate);
        }
    }

    #[test]
    fn test_attenuation_at_frequency() {
        let att_1mhz = BRAIN_WHITE_MATTER.absorption_at_frequency(MHZ_TO_HZ);
        let att_3mhz = BRAIN_WHITE_MATTER.absorption_at_frequency(3.0 * MHZ_TO_HZ);
        assert!(att_3mhz > att_1mhz);
    }
}
