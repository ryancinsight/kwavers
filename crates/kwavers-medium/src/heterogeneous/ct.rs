//! Build a complete, tissue-varying simulation medium from a CT volume.
//!
//! A full forward simulation needs the power-law absorption **exponent** y and
//! the **nonlinearity** B/A to vary by tissue as well as density, sound speed,
//! and absorption. This builder produces a [`HeterogeneousMedium`] whose every
//! acoustic field — density, sound speed,
//! absorption prefactor α₀, exponent y, and B/A — is mapped per-voxel from
//! Hounsfield units via `HuAcousticModel` (air segment included), with the
//! non-acoustic fields
//! (thermal, optical, bubble, elastic, viscous) broadcast from a homogeneous
//! `background` medium. See book Ch4 §4.5.
//!
//! ## References
//! - Aubry J-F et al. (2003). *J. Acoust. Soc. Am.* 113, 84–93 (bounded mixture).
//! - Webb TD et al. (2018). *IEEE TUFFC* 65, 1111–1124 (scanner dependence).
//!
//! Effective propagation loss is not qualified intrinsic absorption; this
//! acoustic builder must not be taken as a validated thermal-material map.
//! - Duck FA (1990). *Physical Properties of Tissue.* (y, B/A)
//! - Connor CW, Hynynen K (2002). *Phys. Med. Biol.* 47(12), 2213–2231. (skull y)

use crate::absorption::power_law::reference_loss_from_decibels_per_centimetre;
use crate::heterogeneous::AbsorptionField;
use crate::heterogeneous::HeterogeneousMedium;
use crate::HomogeneousMedium;
use kwavers_core::constants::hu_mapping::{
    CranialHuProfile, HuAcousticModel, CT_LOSS_REFERENCE_FREQUENCY,
};
use kwavers_core::error::{KwaversError, KwaversResult, MediumError};
use kwavers_grid::Grid;
use leto::Array3;

/// Builder turning a Hounsfield-unit CT volume into a fully-specified,
/// tissue-varying [`HeterogeneousMedium`].
///
/// The HU→property calibration (`HuAcousticModel`) and the background medium
/// are both overridable; defaults are the Schneider (1996) calibration with
/// the dry-air plateau and a water background.
#[derive(Debug)]
pub struct CtMediumBuilder<'a> {
    ct: &'a Array3<f64>,
    grid: &'a Grid,
    model: HuAcousticModel,
    cranial: Option<CranialHuProfile>,
    background: HomogeneousMedium,
}

impl<'a> CtMediumBuilder<'a> {
    /// Start a builder over a CT volume (standard Hounsfield units) and the
    /// simulation grid. Defaults: Schneider calibration with the air plateau,
    /// water background.
    #[must_use]
    pub fn new(ct: &'a Array3<f64>, grid: &'a Grid) -> Self {
        Self {
            ct,
            grid,
            model: HuAcousticModel::default(),
            cranial: None,
            background: HomogeneousMedium::water(grid),
        }
    }

    /// Map density, sound speed, loss, exponent and B/A from the piecewise
    /// cranial profile. Absorption fraction and thermal endpoints still come
    /// from [`HuAcousticModel`], including a Kosciessa bracket applied with
    /// [`Self::with_model`].
    #[must_use]
    pub fn with_cranial_profile(mut self, profile: CranialHuProfile) -> Self {
        self.cranial = Some(profile);
        self
    }

    /// Override the HU→acoustic-property calibration (e.g. a scanner-specific fit).
    #[must_use]
    pub fn with_model(mut self, model: HuAcousticModel) -> Self {
        self.model = model;
        self
    }

    /// Override the background medium whose non-acoustic fields (thermal,
    /// optical, bubble, elastic, viscous) are broadcast across the grid.
    #[must_use]
    pub fn with_background(mut self, background: HomogeneousMedium) -> Self {
        self.background = background;
        self
    }

    /// Assemble the medium. Every acoustic field is mapped per-voxel from HU;
    /// the result is validated against the grid before return.
    /// # Errors
    /// - Returns [`Err`] if the CT volume shape does not match the grid, or if
    ///   the assembled medium fails [`Medium`](crate::Medium) validation.
    pub fn build(self) -> KwaversResult<HeterogeneousMedium> {
        use crate::CoreMedium;

        let dims = self.grid.dimensions();
        if self.ct.shape() != [dims.0, dims.1, dims.2] {
            return Err(KwaversError::DimensionMismatch(format!(
                "CT volume shape {:?} does not match grid {:?}",
                self.ct.shape(),
                dims
            )));
        }

        let model = self.model;
        let cranial = self.cranial;
        let mut medium = HeterogeneousMedium::from_homogeneous(&self.background, self.grid)
            .map_err(|error| MediumError::InitializationFailed {
                reason: format!("invalid background optical properties: {error}"),
            })?;

        // Schneider ρ, c, α, y and B/A, unless a piecewise cranial profile is
        // supplied. Absorption fraction and thermal endpoints follow
        // `HuAcousticModel`, so a Kosciessa bracket still moves those fields.
        if let Some(profile) = cranial {
            medium.reference_frequency = CT_LOSS_REFERENCE_FREQUENCY;
            for i in 0..dims.0 {
                for j in 0..dims.1 {
                    for k in 0..dims.2 {
                        let index = [i, j, k];
                        let properties = profile.properties_from_hu(self.ct[index])?;
                        medium.density[index] = properties.density.into_base();
                        medium.sound_speed[index] = properties.sound_speed.into_base();
                        medium.absorption.set(index, properties.reference_loss);
                        medium.alpha_power.set(index, properties.loss_exponent);
                        medium.nonlinearity[index] = properties.nonlinearity.into_base();
                        medium.b_a[index] = properties.nonlinearity.into_base();
                    }
                }
            }
        } else {
            medium.density = self.ct.mapv(|hu| model.density(hu));
            medium.sound_speed = self.ct.mapv(|hu| model.sound_speed(hu));
            medium.absorption = AbsorptionField::from_base(self.ct.mapv(|hu| {
                reference_loss_from_decibels_per_centimetre(model.absorption(hu)).into_base()
            }));
            medium.alpha_power =
                AbsorptionField::from_base(self.ct.mapv(|hu| model.power_law_exponent(hu)));
            medium.nonlinearity = self.ct.mapv(|hu| model.nonlinearity(hu));
            medium.b_a = medium.nonlinearity.clone();
        }
        medium.absorption_fraction =
            AbsorptionField::from_base(self.ct.mapv(|hu| model.absorption_fraction(hu)));
        medium.specific_heat = self.ct.mapv(|hu| model.specific_heat(hu));
        medium.thermal_conductivity = self.ct.mapv(|hu| model.thermal_conductivity(hu));

        medium.validate(self.grid)?;
        Ok(medium)
    }
}

#[cfg(test)]
mod tests {
    use super::CtMediumBuilder;
    use crate::{AcousticProperties, CoreMedium};
    use kwavers_core::constants::hu_mapping::HuAcousticModel;
    use kwavers_core::error::KwaversError;
    use kwavers_grid::Grid;
    use leto::Array3;

    fn grid_4x4x4() -> Grid {
        Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).expect("valid grid")
    }

    // A CT volume split into a soft-tissue half (HU=0) and a bone half (HU=1000)
    // must produce DISTINCT per-voxel ρ, c, α₀, y, and B/A — the whole point of a
    // complete tissue-varying medium.
    #[test]
    fn ct_medium_resolves_all_acoustic_fields_per_voxel() {
        let grid = grid_4x4x4();
        let mut ct = Array3::<f64>::zeros((4, 4, 4));
        for i in 2..4 {
            for j in 0..4 {
                for k in 0..4 {
                    ct[[i, j, k]] = 1000.0; // bone slab
                }
            }
        }
        let medium = CtMediumBuilder::new(&ct, &grid).build().unwrap();
        let m = HuAcousticModel::default();

        // Soft-tissue voxel (HU=0) vs bone voxel (HU=1000), point access.
        assert_eq!(medium.density(0, 0, 0).into_base(), m.density(0.0));
        assert_eq!(medium.density(3, 0, 0).into_base(), m.density(1000.0));
        assert!(medium.sound_speed(3, 0, 0).into_base() > medium.sound_speed(0, 0, 0).into_base());
        assert!(medium.absorption(3, 0, 0) > medium.absorption(0, 0, 0));
        assert!(medium.nonlinearity(3, 0, 0) > medium.nonlinearity(0, 0, 0));
        assert!(!medium.is_homogeneous());

        // Per-voxel power-law exponent y is exposed through the Medium trait:
        // soft tissue ≈ 1.1, bone ≈ 1.0. The bone half maps to the bone exponent.
        let y_soft = medium.alpha_power(0.0, 0.0, 0.0, &grid);
        let y_bone = medium.alpha_power(3.0e-3, 0.0, 0.0, &grid);
        assert_eq!(y_soft, m.exponent_soft);
        assert_eq!(y_bone, m.exponent_bone);

        // Absorption fraction is mapped per voxel alongside α₀ and y
        // (kwavers #1726): soft tissue 1.00 (explicit), bone 0.28 (Pinton
        // 2012 via Kosciessa 2026), and the absorbed attenuation in bone is
        // the fraction times the total.
        assert_eq!(medium.absorption_fraction_at([0, 0, 0]), 1.0);
        assert_eq!(medium.absorption_fraction_at([3, 0, 0]), 0.28);
        let total_bone = medium.absorption.get([3, 0, 0]).into_base();
        assert_eq!(medium.absorbed_absorption_at([3, 0, 0]), 0.28 * total_bone);
        assert_eq!(medium.absorbed_absorption_at([0, 0, 0]), {
            medium.absorption.get([0, 0, 0]).into_base()
        });
    }

    // Mismatched CT/grid shapes are rejected, not silently truncated.
    #[test]
    fn ct_grid_shape_mismatch_is_rejected() {
        let grid = grid_4x4x4();
        let ct = Array3::<f64>::zeros((4, 4, 3));
        let error = CtMediumBuilder::new(&ct, &grid)
            .build()
            .expect_err("mismatched CT and grid dimensions must fail");
        match error {
            KwaversError::DimensionMismatch(message) => assert_eq!(
                message,
                "CT volume shape [4, 4, 3] does not match grid (4, 4, 4)"
            ),
            other => panic!("expected dimension mismatch, got {other}"),
        }
    }

    // Frequency-resolved absorption uses the per-voxel (α₀, y): bone absorbs far
    // more than soft tissue at the same frequency.
    #[test]
    fn absorption_coefficient_is_frequency_and_tissue_dependent() {
        let grid = grid_4x4x4();
        let mut ct = Array3::<f64>::zeros((4, 4, 4));
        ct[[3, 3, 3]] = 1000.0;
        let medium = CtMediumBuilder::new(&ct, &grid).build().unwrap();
        let f = 1.0e6;
        let a_soft = medium
            .absorption_coefficient(0.0, 0.0, 0.0, &grid, f)
            .into_base();
        let a_bone = medium
            .absorption_coefficient(3.0e-3, 3.0e-3, 3.0e-3, &grid, f)
            .into_base();
        assert!(
            a_bone > a_soft && a_soft >= 0.0,
            "soft={a_soft} bone={a_bone}"
        );
    }

    // `CtMediumBuilder::new` is the default constructor. HU -1000 is air
    // (1.204 kg/m³, 343 m/s) and a water/air interface transmits ≈ 0.11%.
    // HU 1000 stays on the Schneider bone slope.
    #[test]
    fn default_constructor_maps_air_to_physical_transmission() {
        let grid = Grid::new(2, 1, 1, 1e-3, 1e-3, 1e-3).expect("valid grid");
        let mut ct = Array3::<f64>::zeros((2, 1, 1));
        ct[[0, 0, 0]] = -1000.0;
        ct[[1, 0, 0]] = 1000.0;
        let medium = CtMediumBuilder::new(&ct, &grid).build().unwrap();
        let model = HuAcousticModel::default();

        let rho_air = medium.density(0, 0, 0).into_base();
        let c_air = medium.sound_speed(0, 0, 0).into_base();
        let rho_water = model.density(0.0);
        let c_water = model.sound_speed(0.0);
        assert_eq!(rho_air, model.density(-1000.0));
        assert_eq!(c_air, model.sound_speed(-1000.0));
        assert!((rho_air - 1.204).abs() < 1e-12);
        assert!((c_air - 343.0).abs() < 1e-12);
        let ratio = (rho_air * c_air) / (rho_water * c_water);
        let transmitted = 4.0 * ratio / (1.0 + ratio).powi(2);
        assert!(
            (transmitted - 0.001_100_652_531_669_478_8).abs() < 1e-12,
            "water/air intensity transmission {transmitted}"
        );
        assert_eq!(medium.density(1, 0, 0).into_base(), model.density(1000.0));
        assert!((model.density(1000.0) - (1000.0 + 0.96 * 1000.0)).abs() < 1e-9);
        assert!((model.sound_speed(1000.0) - (1500.0 + 0.76 * 1000.0)).abs() < 1e-9);
    }
}
