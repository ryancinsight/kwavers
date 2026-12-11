//! Applying [`PropertyBracket`] property sets to simulation media
//! (kwavers #1728).
//!
//! The named variants live in `kwavers_core::constants::bracketing`
//! (Kosciessa et al. 2026 compilation, as implemented in PRESTUS). This
//! module applies a set to the two medium representations:
//!
//! - [`homogeneous_from_property_set`] builds a [`HomogeneousMedium`] whose
//!   density, sound speed, attenuation prefactor/exponent, thermal
//!   conductivity and specific heat are the set's values;
//! - [`hu_model_for_bracket`] returns the [`HuAcousticModel`] whose
//!   cortical-bone attenuation endpoint is the variant's skull attenuation,
//!   for use with [`CtMediumBuilder::with_model`][crate::heterogeneous::CtMediumBuilder::with_model].
//!
//! Scope note: the sets also carry `absorption_fraction` and `perfusion`.
//! The fraction is applied to media by kwavers #1726 (which adds the
//! medium fields and the HU model's fraction endpoints); when both changes
//! are present, [`hu_model_for_bracket`] is the single place that must
//! additionally set the model's fraction endpoint. Perfusion has no
//! homogeneous-medium field and is carried in the set for thermal solvers
//! that model it per tissue.

use crate::HomogeneousMedium;
use kwavers_core::constants::bracketing::{PropertyBracket, TissuePropertySet};
use kwavers_core::constants::hu_mapping::HuAcousticModel;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;

/// Build a homogeneous medium carrying exactly a property set's acoustic
/// and thermal values. Fields the set does not govern (nonlinearity,
/// viscosity, optical properties) keep the homogeneous defaults.
///
/// # Errors
/// - Returns [`KwaversError::Validation`][kwavers_core::error::KwaversError::Validation]
///   if a set value fails the medium's own validation.
pub fn homogeneous_from_property_set(
    set: &TissuePropertySet,
    grid: &Grid,
) -> KwaversResult<HomogeneousMedium> {
    let mut medium = HomogeneousMedium::new(set.density, set.sound_speed, 0.0, 0.0, grid);
    // The set does not govern nonlinearity; preserve the medium default.
    let nonlinearity = medium.nonlinearity_coefficient();
    medium.set_acoustic_properties(set.attenuation, set.attenuation_power, nonlinearity)?;
    medium.set_thermal_properties(set.thermal_conductivity, set.specific_heat)?;
    Ok(medium)
}

/// The HU→property model with the cortical-bone attenuation endpoint set to
/// the variant's skull attenuation. Density, sound-speed, exponent and B/A
/// mappings are the default Schneider/Aubry calibration, unchanged — a
/// bracket variant changes only the property it names.
#[must_use]
pub fn hu_model_for_bracket(bracket: PropertyBracket) -> HuAcousticModel {
    let mut model = HuAcousticModel::default();
    model.absorption_bone = bracket.skull().attenuation;
    model
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AcousticProperties, CoreMedium, ThermalProperties};
    use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
    use kwavers_core::constants::bracketing::PropertyBracket;

    fn grid_4() -> Grid {
        Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).expect("valid grid")
    }

    // Acceptance (kwavers #1728): variant application changes only the
    // intended fields. For every skull variant, the assembled homogeneous
    // medium carries the set's density, sound speed, α₀, y, conductivity
    // and specific heat — and the fields the set does not govern
    // (nonlinearity) are identical across variants.
    #[test]
    fn homogeneous_application_changes_only_intended_fields() {
        let grid = grid_4();
        let mut nonlinearities = Vec::new();
        for bracket in PropertyBracket::ALL {
            let set = bracket.skull();
            let medium = homogeneous_from_property_set(&set, &grid).unwrap();

            assert_eq!(medium.density(0, 0, 0).into_base(), set.density);
            assert_eq!(medium.sound_speed(0, 0, 0).into_base(), set.sound_speed);
            assert_eq!(
                medium.alpha_power(0.0, 0.0, 0.0, &grid),
                set.attenuation_power
            );
            // α₀ at the 1 MHz reference: dB/(cm·MHz^y) → Np/m.
            let alpha_np_m = medium
                .absorption_coefficient(0.0, 0.0, 0.0, &grid, 1.0e6)
                .into_base();
            let expected = set.attenuation * DB_TO_NP / 0.01;
            assert!(
                (alpha_np_m - expected).abs() / expected < 1e-9,
                "{bracket:?}: α(1 MHz) = {alpha_np_m}, expected {expected}"
            );
            assert_eq!(
                medium.specific_heat(0.0, 0.0, 0.0, &grid).into_base(),
                set.specific_heat
            );
            assert_eq!(
                medium
                    .thermal_conductivity(0.0, 0.0, 0.0, &grid)
                    .into_base(),
                set.thermal_conductivity
            );
            nonlinearities.push(medium.nonlinearity_coefficient());
        }
        assert!(
            nonlinearities.windows(2).all(|w| w[0] == w[1]),
            "nonlinearity is not governed by the set and must not vary: {nonlinearities:?}"
        );
    }

    // Acceptance (kwavers #1728): on the CT path, swapping the bracket
    // changes the bone-voxel absorption endpoint and nothing else — the
    // density and sound-speed maps are bit-identical, and the soft-tissue
    // voxel (bone fraction 0) is untouched.
    #[test]
    fn ct_application_changes_only_the_bone_absorption_endpoint() {
        use crate::heterogeneous::CtMediumBuilder;
        use leto::Array3;

        let grid = grid_4();
        let mut ct = Array3::<f64>::zeros((4, 4, 4));
        for i in 2..4 {
            for j in 0..4 {
                for k in 0..4 {
                    ct[[i, j, k]] = 1000.0;
                }
            }
        }
        let build = |bracket: PropertyBracket| {
            CtMediumBuilder::new(&ct, &grid)
                .with_model(hu_model_for_bracket(bracket))
                .build()
                .unwrap()
        };
        let default = build(PropertyBracket::Default);
        let conservative = build(PropertyBracket::Conservative);

        for index in [[0, 0, 0], [3, 3, 3]] {
            assert_eq!(default.density[index], conservative.density[index]);
            assert_eq!(default.sound_speed[index], conservative.sound_speed[index]);
        }
        // Soft voxel: bone fraction 0 → absorption unchanged.
        assert_eq!(
            default.absorption.get([0, 0, 0]).into_base(),
            conservative.absorption.get([0, 0, 0]).into_base()
        );
        // Bone voxel: absorption follows the variant endpoint (24.4 > 13.3).
        let a_default = default.absorption.get([3, 0, 0]).into_base();
        let a_conservative = conservative.absorption.get([3, 0, 0]).into_base();
        assert!(
            a_conservative > a_default,
            "conservative bone absorption {a_conservative} must exceed default {a_default}"
        );
    }
}
