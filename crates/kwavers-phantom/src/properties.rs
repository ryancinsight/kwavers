use super::types::PhantomTissueType;
use super::PhantomError;
use hyperion::coefficient::hemoglobin_absorption;
use kwavers_core::constants::optical::REFRACTIVE_INDEX_SOFT_TISSUE;
use kwavers_medium::properties::OpticalPropertyData;

/// Compute blood optical properties from Hyperion's hemoglobin spectra.
///
/// # Errors
///
/// Returns [`PhantomError::Hyperion`] when `wavelength_nm` is outside
/// Hyperion's tabulated range, or [`PhantomError::InvalidOpticalProperties`]
/// when the resulting coefficients violate the medium contract.
pub fn compute_blood_properties(
    wavelength_nm: f64,
    so2: f64,
) -> Result<OpticalPropertyData, PhantomError> {
    // Whole-blood hemoglobin: ~150 g/L, about 2.3 mM as tetramer.
    let c_total = 0.0023; // mol/L
    let c_hbo2 = c_total * so2;
    let c_hb = c_total * (1.0 - so2);

    // Hyperion owns the spectra and the Beer-Lambert conversion, so the
    // extinction lookup and the cm-to-m factor no longer live here.
    use aequitas::systems::si::{
        quantities::{Length, MolarConcentration},
        units::{MolePerLiter, Nanometer},
    };
    let mu_a = hemoglobin_absorption::<f64>(
        Length::from_unit::<Nanometer>(wavelength_nm),
        hyperion::coefficient::HemoglobinConcentrations {
            oxy: MolarConcentration::from_unit::<MolePerLiter>(c_hbo2),
            deoxy: MolarConcentration::from_unit::<MolePerLiter>(c_hb),
        },
    )?
    .in_unit::<aequitas::systems::si::units::PerMeter>();

    // Blood scattering coefficient in SI units (m⁻¹): ~200 cm⁻¹ = 20_000 m⁻¹.
    let mu_s = 20_000.0;
    let g = 0.95;
    let n = REFRACTIVE_INDEX_SOFT_TISSUE;

    OpticalPropertyData::new(mu_a, mu_s, g, n).map_err(PhantomError::InvalidOpticalProperties)
}

/// Compute tumor optical properties
///
/// # Errors
///
/// Returns the same optical-property errors as [`compute_blood_properties`].
pub fn compute_tumor_properties(
    wavelength_nm: f64,
    so2: f64,
) -> Result<OpticalPropertyData, PhantomError> {
    // Tumors have enhanced blood content (2-3x normal tissue)
    let blood_props = compute_blood_properties(wavelength_nm, so2)?;

    // Scale absorption by blood volume fraction (~10% for tumors vs 2% for normal)
    // plus soft-tissue background absorption in SI units (m⁻¹): 0.5 cm⁻¹ = 50 m⁻¹.
    let mu_a = blood_props.absorption_coefficient().mul_add(0.1, 50.0);

    // Tumor scattering coefficient in SI units (m⁻¹): 120 cm⁻¹ = 12_000 m⁻¹.
    let mu_s = 12_000.0;
    let g = 0.85;
    let n = REFRACTIVE_INDEX_SOFT_TISSUE;

    OpticalPropertyData::new(mu_a, mu_s, g, n).map_err(PhantomError::InvalidOpticalProperties)
}

/// Get tissue optical properties by type
#[must_use]
pub fn get_tissue_properties(tissue_type: PhantomTissueType) -> OpticalPropertyData {
    match tissue_type {
        PhantomTissueType::SkinEpidermis => OpticalPropertyData::skin_epidermis(),
        PhantomTissueType::SkinDermis => OpticalPropertyData::skin_dermis(),
        PhantomTissueType::Fat => OpticalPropertyData::fat(),
        PhantomTissueType::Muscle => OpticalPropertyData::muscle(),
        PhantomTissueType::Liver => OpticalPropertyData::liver(),
        PhantomTissueType::Brain => OpticalPropertyData::brain_gray_matter(),
        PhantomTissueType::Bone => OpticalPropertyData::bone_cortical(),
        PhantomTissueType::Custom(_) => OpticalPropertyData::soft_tissue(),
    }
}
