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
//! `absorption_fraction` is stored on the homogeneous medium and on the HU
//! model's bone and soft endpoints. Perfusion has no medium field and stays
//! on the set for thermal solvers that model it per tissue.
//!
//! [`hu_model_for_bracket`] is the Kosciessa compilation, not
//! [`HuAcousticModel::default`]. In particular the default bracket moves the
//! bone attenuation endpoint off `ACOUSTIC_ABSORPTION_SKULL_MIN`. Density and
//! sound speed, including the air segment below the fat anchor, stay on that
//! default calibration.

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
    medium.set_absorption_fraction(set.absorption_fraction)?;
    Ok(medium)
}

/// HU calibration for one bracket.
///
/// Soft attenuation and its exponent come from the brain set. Bone attenuation
/// and absorption fraction come from the skull set, as do the bone thermal
/// endpoints; soft thermal endpoints come from the brain set. Density and
/// sound speed, including the air segment, stay on the Schneider default.
/// This default bracket is the Kosciessa central set, not
/// [`HuAcousticModel::default`].
#[must_use]
pub fn hu_model_for_bracket(bracket: PropertyBracket) -> HuAcousticModel {
    let mut model = HuAcousticModel::default();
    let skull = bracket.skull();
    let brain = bracket.brain();
    model.absorption_bone = skull.attenuation;
    model.absorption_fraction_bone = skull.absorption_fraction;
    model.exponent_bone = skull.attenuation_power;
    model.thermal_conductivity_bone = skull.thermal_conductivity;
    model.specific_heat_bone = skull.specific_heat;
    model.absorption_soft = brain.attenuation;
    model.absorption_fraction_soft = brain.absorption_fraction;
    model.exponent_soft = brain.attenuation_power;
    model.thermal_conductivity_soft = brain.thermal_conductivity;
    model.specific_heat_soft = brain.specific_heat;
    model
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AcousticProperties, CoreMedium, ThermalProperties};
    use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
    use kwavers_core::constants::bracketing::PropertyBracket;
    use kwavers_core::constants::hu_mapping::HuAcousticModel;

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
            assert_eq!(medium.absorption_fraction(), set.absorption_fraction);
            nonlinearities.push(medium.nonlinearity_coefficient());
        }
        assert!(
            nonlinearities.windows(2).all(|w| w[0] == w[1]),
            "nonlinearity is not governed by the set and must not vary: {nonlinearities:?}"
        );
    }

    // The Kosciessa default is not today's Schneider bone endpoint.
    #[test]
    fn default_bracket_is_not_the_schneider_bone_endpoint() {
        let bracket = hu_model_for_bracket(PropertyBracket::Default);
        let schneider = HuAcousticModel::default();
        assert_ne!(bracket.absorption_bone, schneider.absorption_bone);
        assert_eq!(bracket.density_water, schneider.density_water);
        assert_eq!(
            bracket.sound_speed_per_hu_bone,
            schneider.sound_speed_per_hu_bone
        );
    }

    // On the CT path, density and sound speed stay on the Schneider map.
    // Soft α₀ and y follow the brain set, bone α₀ and fraction follow the
    // skull set, and thermal endpoints move with the bracket.
    #[test]
    fn ct_application_moves_bracketed_endpoints_only() {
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
        let soft = [0, 0, 0];
        let bone = [3, 0, 0];
        assert!(
            conservative.absorption.get(soft).into_base()
                > default.absorption.get(soft).into_base()
        );
        assert!(
            conservative.absorption.get(bone).into_base()
                > default.absorption.get(bone).into_base()
        );
        assert_ne!(
            default.alpha_power.get(soft).into_base(),
            conservative.alpha_power.get(soft).into_base()
        );
        assert!((default.absorption_fraction.get(bone).into_base() - 0.28).abs() < 1e-12);
        assert!((conservative.absorption_fraction.get(bone).into_base() - 1.0).abs() < 1e-12);
        assert_ne!(
            default.specific_heat[soft],
            conservative.specific_heat[soft]
        );
        assert_ne!(
            default.specific_heat[bone],
            conservative.specific_heat[bone]
        );
        assert_ne!(
            default.thermal_conductivity[bone],
            conservative.thermal_conductivity[bone]
        );
    }
}
