//! Continuous CT Hounsfield-Unit → acoustic-property mapping for tissue-varying
//! simulation media.
//!
//! A clinical CT volume must be turned into the three spatially-varying fields a
//! wave solver consumes — mass density `ρ`, sound speed `c`, and power-law
//! absorption prefactor `α₀`. A *binary* bone/not-bone threshold collapses every
//! soft tissue to one density and erases fat/muscle/liver/marrow contrast; a full
//! patient simulation needs a **continuous** map that resolves the whole HU axis.
//!
//! This model operates in **standard HU** (water = 0, air ≈ −1000, cortical bone
//! ≈ +1000…+2000) — the convention CT scanners report and the one Schneider,
//! Aubry, Marsac, and Connor use. It is the standard-HU counterpart to
//! [`super::hounsfield::HounsfieldUnits`], which mirrors k-wave's CT-number
//! convention (water ≈ 1000) for bit-level k-wave parity; the two are *not*
//! interchangeable input scalings.
//!
//! ## Calibration is scanner-dependent
//! Webb et al. (2018) showed the HU→velocity slope in skull bone ranges from
//! ~0.37 to ~1.8 m·s⁻¹·HU⁻¹ depending on photon energy and reconstruction kernel
//! (best R² ≈ 0.53), so **no single mapping is universal**. The coefficients are
//! therefore public fields: [`HuAcousticModel::default`] is the Schneider (1996)
//! whole-range linear fit — which matches Webb's 120-kVp bone-kernel measurement
//! (0.75 m·s⁻¹·HU⁻¹) — and a caller may override any coefficient for a specific
//! scanner calibration.
//!
//! [`CranialHuProfile`] is a separate piecewise gas/fat/water/cortical profile.
//! [`HuAcousticModel::default`] keeps the Schneider density and sound-speed
//! slopes at and above the fat anchor (HU -100). At and below the shared air
//! anchor (HU -950) density and sound speed are dry air, with a linear lung
//! segment between the two anchors. On either path the absorption fraction is
//! the attenuation-weighted share of the loss that path stores. Kosciessa
//! brackets overwrite the absorption, fraction, and thermal endpoints and
//! leave the density and sound-speed map, air segment included.
//!
//! ## References
//! - Schneider U, Pedroni E, Lomax A (1996). *Phys. Med. Biol.* 41(1), 111–124.
//! - Aubry J-F et al. (2003). *J. Acoust. Soc. Am.* 113(1), 84–93.
//! - Connor CW, Hynynen K (2002). *Phys. Med. Biol.* 47(12), 2213–2231.
//! - Webb TD et al. (2018). *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 65(7), 1111–1124.

use super::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_AIR, SOUND_SPEED_WATER_SIM};
use super::thermodynamic::{SPECIFIC_HEAT_WATER, THERMAL_CONDUCTIVITY_WATER};
use super::tissue_acoustics::{
    ABSORPTION_FRACTION_SKULL, ABSORPTION_FRACTION_SOFT_TISSUE, ACOUSTIC_ABSORPTION_BRAIN,
    ACOUSTIC_ABSORPTION_SKULL_MIN, B_OVER_A_BONE, B_OVER_A_SOFT_TISSUE, DENSITY_AIR,
    SOFT_TISSUE_ABSORPTION_POWER_Y,
};

use crate::acoustic_loss::{EffectivePropagationLoss, ReferenceLossLaw};
use crate::error::{KwaversError, KwaversResult};
use crate::units::{
    reference_loss_from_decibels_per_centimetre, reference_loss_to_decibels_per_centimetre,
};
use aequitas::systems::si::quantities::{
    AcousticImpedance, Dimensionless, Frequency, MassDensity, ReciprocalLength, Velocity,
};

/// Standard HU of the dry-air plateau on both default calibrations.
const REFERENCE_AIR_HU: f64 = -950.0;
/// Standard HU where the default Schneider slopes resume (fat).
const REFERENCE_FAT_HU: f64 = -100.0;

/// Absorbed share of a two-endpoint linear loss blend.
///
/// `weight` is the right-hand weight in a common loss unit:
/// `α = (1−w) α_left + w α_right` and
/// `α_abs = (1−w) α_left f_left + w α_right f_right`.
/// The fraction is `α_abs / α`. A zero blend has no heat to assign.
fn attenuation_weighted_fraction(
    weight: f64,
    alpha_left: f64,
    alpha_right: f64,
    fraction_left: f64,
    fraction_right: f64,
) -> f64 {
    let left = (1.0 - weight) * alpha_left;
    let right = weight * alpha_right;
    let total = left + right;
    if total == 0.0 {
        return 0.0;
    }
    (left * fraction_left + right * fraction_right) / total
}

/// Finite standard Hounsfield coordinate.
///
/// Aequitas 0.5.0, the version this workspace publishes against, has no
/// `systems::ct` module. This newtype is the finite-HU gate that module
/// would have provided.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct StandardHu(f64);

impl StandardHu {
    /// Accept a finite HU scalar.
    #[must_use]
    pub fn try_from_hu(hu: f64) -> Option<Self> {
        hu.is_finite().then_some(Self(hu))
    }

    /// The stored HU scalar.
    #[must_use]
    pub fn into_hu(self) -> f64 {
        self.0
    }

    /// Finite `self - earlier`.
    #[must_use]
    pub fn checked_difference(self, earlier: Self) -> Option<HuInterval> {
        let delta = self.0 - earlier.0;
        delta.is_finite().then_some(HuInterval(delta))
    }
}

/// A finite difference of two standard-HU coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuInterval(f64);

impl HuInterval {
    /// Finite `self / width`.
    #[must_use]
    pub fn checked_ratio(self, width: Self) -> Option<Dimensionless> {
        if width.0 == 0.0 {
            return None;
        }
        let ratio = self.0 / width.0;
        ratio.is_finite().then(|| Dimensionless::from_base(ratio))
    }
}

/// Continuous, calibration-parameterized HU → {ρ, c, α₀} map (standard HU).
///
/// All fields are public so a caller can substitute a scanner-specific
/// calibration; [`Default`] is the Schneider (1996) / Aubry (2003) reference fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuAcousticModel {
    /// Density at HU = 0 (water) [kg·m⁻³].
    pub density_water: f64,
    /// Density slope dρ/dHU [kg·m⁻³·HU⁻¹].
    pub density_per_hu: f64,
    /// Lower density clamp (air) [kg·m⁻³] — guards extreme-negative HU voxels.
    pub density_floor: f64,
    /// Sound speed at HU = 0 (water) [m·s⁻¹].
    pub sound_speed_water: f64,
    /// Sound-speed slope below water (HU < 0) [m·s⁻¹·HU⁻¹].
    pub sound_speed_per_hu_soft: f64,
    /// Sound-speed slope at/above water (HU ≥ 0) [m·s⁻¹·HU⁻¹].
    pub sound_speed_per_hu_bone: f64,
    /// Lower sound-speed clamp (air) [m·s⁻¹].
    pub sound_speed_floor: f64,
    /// Standard HU at and below which density and sound speed are the air floors.
    ///
    /// The reference value is −950, the gas anchor of [`CranialHuProfile::default`].
    /// Require `air_hu < fat_hu` for a lung segment; otherwise every voxel at or
    /// below `air_hu` is air and the Schneider line covers the rest.
    pub air_hu: f64,
    /// Standard HU where the air–fat segment rejoins the Schneider slopes.
    ///
    /// The reference value is −100 (fat). Tissue and bone at and above this
    /// coordinate keep the Schneider density and sound-speed slopes. The
    /// reference configuration has `fat_hu < 0`, so the water kink stays on
    /// the Schneider line.
    pub fat_hu: f64,
    /// HU at which a voxel is fully cortical bone (bone-fraction denominator).
    pub cortical_hu: f64,
    /// Soft-tissue absorption prefactor α₀ [dB·cm⁻¹·MHz⁻ʸ].
    pub absorption_soft: f64,
    /// Cortical-bone absorption prefactor α₀ [dB·cm⁻¹·MHz⁻ʸ].
    pub absorption_bone: f64,
    /// Soft-tissue power-law absorption exponent y (α ∝ fʸ).
    pub exponent_soft: f64,
    /// Cortical-bone power-law absorption exponent y.
    pub exponent_bone: f64,
    /// Soft-tissue acoustic nonlinearity parameter B/A.
    pub bovera_soft: f64,
    /// Cortical-bone acoustic nonlinearity parameter B/A.
    pub bovera_bone: f64,
    /// Soft-tissue thermal conductivity [W/(m·K)].
    pub thermal_conductivity_soft: f64,
    /// Cortical-bone thermal conductivity [W/(m·K)].
    pub thermal_conductivity_bone: f64,
    /// Soft-tissue specific heat [J/(kg·K)].
    pub specific_heat_soft: f64,
    /// Cortical-bone specific heat [J/(kg·K)].
    pub specific_heat_bone: f64,
    /// Soft-tissue absorption fraction (absorbed share of total attenuation).
    pub absorption_fraction_soft: f64,
    /// Cortical-bone absorption fraction (absorbed share of total attenuation).
    pub absorption_fraction_bone: f64,
}

impl Default for HuAcousticModel {
    /// Schneider (1996) density and sound speed from the fat anchor upward,
    /// the shared air plateau at and below HU -950, and the Aubry/Connor
    /// soft↔cortical absorption blend.
    fn default() -> Self {
        Self {
            density_water: DENSITY_WATER_NOMINAL,           // 1000
            density_per_hu: 0.96,                           // Schneider 1996
            density_floor: DENSITY_AIR,                     // 1.204
            sound_speed_water: SOUND_SPEED_WATER_SIM,       // 1500
            sound_speed_per_hu_soft: 0.50,                  // Schneider, HU < 0
            sound_speed_per_hu_bone: 0.76, // Schneider, HU ≥ 0 (≈ Webb 120 kVp 0.75)
            sound_speed_floor: SOUND_SPEED_AIR, // 343
            air_hu: REFERENCE_AIR_HU,      // -950, dry-air plateau
            fat_hu: REFERENCE_FAT_HU,      // -100, Schneider resumes
            cortical_hu: 1000.0,           // HU of fully cortical bone
            absorption_soft: ACOUSTIC_ABSORPTION_BRAIN, // 0.5 dB/cm/MHz
            absorption_bone: ACOUSTIC_ABSORPTION_SKULL_MIN, // 8.0 dB/cm/MHz
            exponent_soft: SOFT_TISSUE_ABSORPTION_POWER_Y, // 1.1 (Duck 1990)
            exponent_bone: 1.0,            // skull α ∝ f¹ (Connor & Hynynen 2002)
            bovera_soft: B_OVER_A_SOFT_TISSUE, // 6.5 (Duck 1990)
            bovera_bone: B_OVER_A_BONE,    // 8.0
            // Water, so an unbracketed CT build keeps the water background thermal
            // field. Bracket variants replace both endpoints.
            thermal_conductivity_soft: THERMAL_CONDUCTIVITY_WATER,
            thermal_conductivity_bone: THERMAL_CONDUCTIVITY_WATER,
            specific_heat_soft: SPECIFIC_HEAT_WATER,
            specific_heat_bone: SPECIFIC_HEAT_WATER,
            absorption_fraction_soft: ABSORPTION_FRACTION_SOFT_TISSUE, // 1.00, explicit
            absorption_fraction_bone: ABSORPTION_FRACTION_SKULL, // 0.28 (Pinton 2012 via Kosciessa 2026)
        }
    }
}

impl HuAcousticModel {
    /// Mass density [kg·m⁻³] for a standard-HU voxel.
    ///
    /// Air plateau `ρ_floor` at and below [`Self::air_hu`], linear from that
    /// plateau to the Schneider density at [`Self::fat_hu`], then
    /// `ρ(HU) = max(ρ_water + (dρ/dHU)·HU, ρ_floor)`. Continuous at both
    /// joints. The reference fit resolves air (HU ≤ −950 → 1.204), fat
    /// (−100 → 904), water (0 → 1000), muscle (≈ 50 → 1048), and cortical
    /// bone (1000 → 1960). Absorption does not follow this segment.
    #[must_use]
    pub fn density(&self, hu: f64) -> f64 {
        self.with_air_segment(hu, self.density_floor, |model, h| {
            model.schneider_density(h)
        })
    }

    /// Sound speed [m·s⁻¹] for a standard-HU voxel.
    ///
    /// Air plateau `c_floor` at and below [`Self::air_hu`], linear from that
    /// plateau to the Schneider speed at [`Self::fat_hu`], then the bilinear
    /// Schneider fit (soft-tissue slope for HU < 0, bone slope for HU ≥ 0),
    /// still clamped to the air floor. Continuous at the air anchor, the fat
    /// anchor, and the water crossing. The reference plateau is 343 m/s, so
    /// HU −1000 is air rather than the Schneider extrapolation at 1000 m/s.
    #[must_use]
    pub fn sound_speed(&self, hu: f64) -> f64 {
        self.with_air_segment(hu, self.sound_speed_floor, |model, h| {
            model.schneider_sound_speed(h)
        })
    }

    /// Schneider density, including the air floor, with no lung segment.
    fn schneider_density(&self, hu: f64) -> f64 {
        self.density_per_hu
            .mul_add(hu, self.density_water)
            .max(self.density_floor)
    }

    /// Bilinear Schneider sound speed, including the air floor.
    fn schneider_sound_speed(&self, hu: f64) -> f64 {
        let slope = if hu < 0.0 {
            self.sound_speed_per_hu_soft
        } else {
            self.sound_speed_per_hu_bone
        };
        slope
            .mul_add(hu, self.sound_speed_water)
            .max(self.sound_speed_floor)
    }

    /// Air plateau, linear lung segment, then `schneider` at and above `fat_hu`.
    fn with_air_segment(&self, hu: f64, air: f64, schneider: impl Fn(&Self, f64) -> f64) -> f64 {
        // A non-finite HU is not a material. `.max` would otherwise turn NaN
        // into the air floor.
        if !hu.is_finite() {
            return f64::NAN;
        }
        if hu <= self.air_hu {
            return air;
        }
        if self.air_hu < self.fat_hu && hu < self.fat_hu {
            let weight = (hu - self.air_hu) / (self.fat_hu - self.air_hu);
            let fat = schneider(self, self.fat_hu);
            return (1.0 - weight).mul_add(air, weight * fat);
        }
        schneider(self, hu)
    }

    /// Bone volume fraction `φ = clamp(HU / cortical_HU, 0, 1)` — the porosity
    /// proxy that drives the soft↔bone absorption blend (Aubry 2003).
    #[must_use]
    pub fn bone_fraction(&self, hu: f64) -> f64 {
        (hu / self.cortical_hu).clamp(0.0, 1.0)
    }

    /// Power-law absorption prefactor α₀ [dB·cm⁻¹·MHz⁻ʸ], linearly blended from
    /// soft tissue to cortical bone by [`Self::bone_fraction`].
    #[must_use]
    pub fn absorption(&self, hu: f64) -> f64 {
        let phi = self.bone_fraction(hu);
        (1.0 - phi).mul_add(self.absorption_soft, phi * self.absorption_bone)
    }

    /// Power-law absorption exponent y (α ∝ fʸ), blended soft → cortical by
    /// [`Self::bone_fraction`]. Soft tissue ≈ 1.1, skull ≈ 1.0 — both branches
    /// of the CT-derived medium need their own exponent, not a single global y.
    #[must_use]
    pub fn power_law_exponent(&self, hu: f64) -> f64 {
        let phi = self.bone_fraction(hu);
        (1.0 - phi).mul_add(self.exponent_soft, phi * self.exponent_bone)
    }

    /// Acoustic nonlinearity parameter B/A, blended soft → cortical bone by
    /// [`Self::bone_fraction`].
    #[must_use]
    pub fn nonlinearity(&self, hu: f64) -> f64 {
        let phi = self.bone_fraction(hu);
        (1.0 - phi).mul_add(self.bovera_soft, phi * self.bovera_bone)
    }

    /// Thermal conductivity [W/(m·K)], blended soft → bone by [`Self::bone_fraction`].
    #[must_use]
    pub fn thermal_conductivity(&self, hu: f64) -> f64 {
        let phi = self.bone_fraction(hu);
        (1.0 - phi).mul_add(
            self.thermal_conductivity_soft,
            phi * self.thermal_conductivity_bone,
        )
    }

    /// Specific heat [J/(kg·K)], blended soft → bone by [`Self::bone_fraction`].
    #[must_use]
    pub fn specific_heat(&self, hu: f64) -> f64 {
        let phi = self.bone_fraction(hu);
        (1.0 - phi).mul_add(self.specific_heat_soft, phi * self.specific_heat_bone)
    }

    /// Absorption fraction (absorbed share of total attenuation, dimensionless).
    ///
    /// Total attenuation blends linearly in bone fraction `φ`, and so does the
    /// absorbed attenuation `α_abs(φ) = (1−φ) α_s f_s + φ α_b f_b`. The fraction
    /// stored per voxel is the attenuation-weighted ratio `α_abs / α_total`,
    /// which equals the linear blend of `f_s` and `f_b` only at `φ = 0` and
    /// `φ = 1`. Heat-source paths then use `α_abs = fraction · α_total`
    /// (kwavers #1726). Soft tissue is 1.00; cortical bone is 0.28
    /// (Pinton et al. 2012, as compiled by Kosciessa et al. 2026). Bracket
    /// variants replace both endpoints.
    #[must_use]
    pub fn absorption_fraction(&self, hu: f64) -> f64 {
        attenuation_weighted_fraction(
            self.bone_fraction(hu),
            self.absorption_soft,
            self.absorption_bone,
            self.absorption_fraction_soft,
            self.absorption_fraction_bone,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::HuAcousticModel;
    use crate::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
    use crate::constants::tissue_acoustics::{DENSITY_AIR, DENSITY_FAT};

    // Water (HU = 0) recovers the nominal water density and sound speed exactly —
    // the calibration anchor both Schneider segments pass through.
    #[test]
    fn water_anchor_is_exact() {
        let m = HuAcousticModel::default();
        assert!((m.density(0.0) - DENSITY_WATER_NOMINAL).abs() < 1e-9);
        assert!((m.sound_speed(0.0) - SOUND_SPEED_WATER_SIM).abs() < 1e-9);
    }

    // Distinct soft tissues map to DISTINCT properties — the whole point of
    // replacing the binary threshold. Fat < water < muscle < cortical bone.
    #[test]
    fn soft_tissues_are_resolved_distinctly() {
        let m = HuAcousticModel::default();
        let (rho_fat, rho_water, rho_muscle, rho_bone) = (
            m.density(-100.0),
            m.density(0.0),
            m.density(50.0),
            m.density(1000.0),
        );
        assert!(
            rho_fat < rho_water && rho_water < rho_muscle && rho_muscle < rho_bone,
            "densities not strictly ordered: fat={rho_fat} water={rho_water} muscle={rho_muscle} bone={rho_bone}"
        );
        // Fat at HU = −100 lands near the tabulated adipose density (928 kg/m³).
        assert!(
            (rho_fat - DENSITY_FAT).abs() < 30.0,
            "fat density {rho_fat} far from tabulated {DENSITY_FAT}"
        );
        // Cortical bone at HU = 1000 lands in the physiological band.
        assert!(
            (1900.0..=2000.0).contains(&rho_bone),
            "bone density {rho_bone} kg/m³"
        );
    }

    // Sound speed is continuous at the HU = 0 slope change (both Schneider
    // segments evaluate to c_water there).
    #[test]
    fn sound_speed_continuous_at_water_crossing() {
        let m = HuAcousticModel::default();
        let below = m.sound_speed(-1e-6);
        let above = m.sound_speed(1e-6);
        assert!(
            (below - above).abs() < 1e-3,
            "discontinuity at HU=0: {below} vs {above}"
        );
        // Bone is faster than soft tissue.
        assert!(m.sound_speed(1000.0) > m.sound_speed(0.0));
    }

    // Air floors clamp deep-negative (gas) voxels to physical air values rather
    // than the unphysical negative density / sub-300 m/s the raw line would give.
    #[test]
    fn deep_negative_hu_clamps_to_air_floor() {
        let m = HuAcousticModel::default();
        assert!((m.density(-5000.0) - DENSITY_AIR).abs() < 1e-9);
        assert_eq!(m.sound_speed(-5000.0), m.sound_speed_floor);
    }

    // Absorption blends monotonically from soft tissue (φ=0) to cortical bone
    // (φ=1) and the endpoints equal the calibrated prefactors exactly.
    #[test]
    fn absorption_blends_soft_to_bone() {
        let m = HuAcousticModel::default();
        assert!((m.absorption(0.0) - m.absorption_soft).abs() < 1e-12);
        assert!((m.absorption(1000.0) - m.absorption_bone).abs() < 1e-12);
        let mid = m.absorption(500.0);
        assert!(
            (mid - 0.5 * (m.absorption_soft + m.absorption_bone)).abs() < 1e-9,
            "midpoint absorption {mid} not the soft/bone average"
        );
        assert!(m.bone_fraction(-200.0) == 0.0 && m.bone_fraction(3000.0) == 1.0);
    }

    // Power-law exponent and B/A blend monotonically soft → bone, hitting the
    // calibrated endpoints exactly: a complete CT-derived medium needs per-voxel
    // y and B/A, not just ρ, c, α₀.
    #[test]
    fn exponent_and_nonlinearity_blend_soft_to_bone() {
        let m = HuAcousticModel::default();
        assert!((m.power_law_exponent(0.0) - m.exponent_soft).abs() < 1e-12);
        assert!((m.power_law_exponent(1000.0) - m.exponent_bone).abs() < 1e-12);
        assert!((m.nonlinearity(0.0) - m.bovera_soft).abs() < 1e-12);
        assert!((m.nonlinearity(1000.0) - m.bovera_bone).abs() < 1e-12);
        // Soft tissue (1.1) decreases toward skull (1.0) as bone fraction rises.
        assert!(m.power_law_exponent(500.0) < m.exponent_soft);
        assert!(m.power_law_exponent(500.0) > m.exponent_bone);
        // B/A rises soft → bone.
        assert!(m.nonlinearity(500.0) > m.bovera_soft && m.nonlinearity(500.0) < m.bovera_bone);
    }

    // The fraction is attenuation-weighted, so α_abs(φ) = (1−φ)α_s f_s + φ α_b f_b.
    // A linear blend of the fractions over-states mixed-voxel heating.
    #[test]
    fn absorption_fraction_is_attenuation_weighted() {
        let m = HuAcousticModel::default();
        assert!((m.absorption_fraction(0.0) - 1.0).abs() < 1e-12);
        assert!((m.absorption_fraction(1000.0) - 0.28).abs() < 1e-12);
        for hu in [250.0, 500.0, 750.0] {
            let phi = m.bone_fraction(hu);
            let absorbed = (1.0 - phi) * m.absorption_soft * m.absorption_fraction_soft
                + phi * m.absorption_bone * m.absorption_fraction_bone;
            let total = m.absorption(hu);
            assert!(
                (m.absorption_fraction(hu) * total - absorbed).abs() < 1e-12,
                "HU {hu}: fraction·α = {}, mixture α_abs = {absorbed}",
                m.absorption_fraction(hu) * total
            );
        }
        // HU 250 is about twice the linear-fraction product and exactly the mixture.
        let linear = {
            let phi = m.bone_fraction(250.0);
            let fraction =
                (1.0 - phi) * m.absorption_fraction_soft + phi * m.absorption_fraction_bone;
            fraction * m.absorption(250.0)
        };
        let mixture = m.absorption_fraction(250.0) * m.absorption(250.0);
        assert!(
            (mixture - 0.935).abs() < 1e-12 && linear > 1.9 * mixture,
            "HU 250 mixture {mixture}, linear product {linear}"
        );
        assert!(
            m.absorption_fraction(250.0) > m.absorption_fraction(500.0)
                && m.absorption_fraction(500.0) > m.absorption_fraction(750.0)
        );
    }

    // HU -1000 is the air plateau: ρ ≈ 1.204 kg/m³, c = 343 m/s. The
    // water/air intensity transmission is 4Z_a Z_w / (Z_a + Z_w)² ≈ 0.11%.
    // Schneider tissue and bone stay on the linear slopes.
    #[test]
    fn default_air_range_transmits_like_physical_air() {
        use crate::constants::fundamental::SOUND_SPEED_AIR;

        let m = HuAcousticModel::default();
        assert_eq!(m.density(-1000.0), DENSITY_AIR);
        assert_eq!(m.density(-1024.0), DENSITY_AIR);
        assert_eq!(m.density(m.air_hu), DENSITY_AIR);
        assert_eq!(m.sound_speed(-1000.0), SOUND_SPEED_AIR);
        assert_eq!(m.sound_speed(-1024.0), SOUND_SPEED_AIR);
        assert_eq!(m.sound_speed(m.air_hu), SOUND_SPEED_AIR);
        let cranial = super::CranialHuProfile::default();
        for hu in [-1024.0, -1000.0, m.air_hu, -800.0, m.fat_hu] {
            assert!(
                (m.density(hu) - cranial.density(hu)).abs() < 1e-9,
                "density at {hu}"
            );
            assert!(
                (m.sound_speed(hu) - cranial.sound_speed(hu)).abs() < 1e-9,
                "sound speed at {hu}"
            );
        }

        let z_air = m.density(-1000.0) * m.sound_speed(-1000.0);
        let z_water = m.density(0.0) * m.sound_speed(0.0);
        let ratio = z_air / z_water;
        let transmitted = 4.0 * ratio / (1.0 + ratio).powi(2);
        let reflected = ((ratio - 1.0) / (ratio + 1.0)).powi(2);
        assert!(
            (transmitted - 0.001_100_652_531_669_478_8).abs() < 1e-12,
            "water/air intensity transmission {transmitted}"
        );
        assert!((transmitted + reflected - 1.0).abs() < 1e-12);

        // Fat, water, and cortical bone stay on the Schneider line.
        assert!((m.density(-100.0) - (1000.0 + 0.96 * -100.0)).abs() < 1e-9);
        assert!((m.sound_speed(-100.0) - (1500.0 + 0.50 * -100.0)).abs() < 1e-9);
        assert!((m.density(0.0) - 1000.0).abs() < 1e-12);
        assert!((m.sound_speed(0.0) - 1500.0).abs() < 1e-12);
        assert!((m.density(1000.0) - (1000.0 + 0.96 * 1000.0)).abs() < 1e-9);
        assert!((m.sound_speed(1000.0) - (1500.0 + 0.76 * 1000.0)).abs() < 1e-9);
        assert!((m.density(50.0) - (1000.0 + 0.96 * 50.0)).abs() < 1e-9);

        // C0 at the air plateau, the fat rejoin, and the water kink.
        for hu in [m.air_hu, m.fat_hu, 0.0] {
            assert!(
                (m.density(hu - 1e-6) - m.density(hu + 1e-6)).abs() < 1e-4,
                "density jump at {hu}"
            );
            assert!(
                (m.sound_speed(hu - 1e-6) - m.sound_speed(hu + 1e-6)).abs() < 1e-4,
                "sound-speed jump at {hu}"
            );
        }
        assert!(m.density(-800.0) > DENSITY_AIR && m.density(-800.0) < m.density(-100.0));
        assert!(m.density(f64::NAN).is_nan());
    }
}

/// Common frequency for the CT reference loss; not an operating frequency.
pub const CT_LOSS_REFERENCE_FREQUENCY: Frequency =
    Frequency::from_base(super::REFERENCE_FREQUENCY_HZ);

/// Calibrated voxel properties in canonical units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtAcousticProperties {
    /// Mass density.
    pub density: MassDensity,
    /// Longitudinal sound speed.
    pub sound_speed: Velocity,
    /// Effective pressure-amplitude propagation loss at 1 MHz.
    /// This is not validated intrinsic absorption for thermal deposition.
    pub reference_loss: ReciprocalLength,
    /// Frequency exponent of the empirical propagation loss.
    pub loss_exponent: Dimensionless,
    /// Acoustic nonlinearity B/A.
    pub nonlinearity: Dimensionless,
}

impl CtAcousticProperties {
    /// Derived acoustic impedance, with no duplicated storage.
    #[must_use]
    pub fn impedance(self) -> AcousticImpedance {
        self.density * self.sound_speed
    }

    /// Validated effective propagation law at the CT reference frequency.
    ///
    /// # Errors
    /// Rejects invalid reference loss or exponent.
    pub fn propagation_loss(self) -> KwaversResult<EffectivePropagationLoss> {
        ReferenceLossLaw::new(
            self.reference_loss,
            CT_LOSS_REFERENCE_FREQUENCY,
            self.loss_exponent,
        )
        .map(EffectivePropagationLoss::new)
    }

    fn is_valid(self) -> bool {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let nonnegative = |x: f64| x.is_finite() && x >= 0.0;
        positive(self.density.into_base())
            && positive(self.sound_speed.into_base())
            && nonnegative(self.reference_loss.into_base())
            && nonnegative(self.loss_exponent.into_base())
            && nonnegative(self.nonlinearity.into_base())
    }

    fn interpolate(self, other: Self, weight: Dimensionless) -> Self {
        let complement = Dimensionless::from_base(1.0) - weight;
        Self {
            density: self.density * complement + other.density * weight,
            sound_speed: self.sound_speed * complement + other.sound_speed * weight,
            reference_loss: self.reference_loss * complement + other.reference_loss * weight,
            loss_exponent: self.loss_exponent * complement + other.loss_exponent * weight,
            nonlinearity: self.nonlinearity * complement + other.nonlinearity * weight,
        }
    }
}

/// One typed calibration anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtCalibrationPoint {
    /// Standard HU coordinate.
    pub hu: StandardHu,
    /// Material properties at the anchor.
    pub properties: CtAcousticProperties,
}

/// Continuous piecewise-linear cranial reference model, bounded by its
/// configured gas and cortical endpoints. Scanner-specific anchors are
/// validated once at construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CranialHuProfile {
    points: [CtCalibrationPoint; 4],
}

impl CranialHuProfile {
    /// Construct a scanner-specific gas/fat/water/cortical profile.
    ///
    /// # Errors
    /// Rejects unordered/nonrepresentable HU intervals or nonphysical
    /// coefficients. The endpoint coordinates must straddle the water anchor.
    pub fn new(points: [CtCalibrationPoint; 4]) -> KwaversResult<Self> {
        if points[0].hu.into_hu() >= points[1].hu.into_hu()
            || points[1].hu.into_hu() >= 0.0
            || points[2].hu.into_hu() != 0.0
            || points[3].hu.into_hu() <= 0.0
            || points.iter().any(|p| !p.properties.is_valid())
            || points
                .windows(2)
                .any(|p| p[1].hu.checked_difference(p[0].hu).is_none())
        {
            return Err(KwaversError::InvalidInput(
                "Invalid CT calibration anchors".into(),
            ));
        }
        Ok(Self { points })
    }

    /// Return the validated calibration anchors.
    #[must_use]
    pub const fn points(&self) -> &[CtCalibrationPoint; 4] {
        &self.points
    }

    /// Evaluate a standard-HU voxel, clamping at the profile endpoints.
    ///
    /// # Errors
    /// Rejects nonrepresentable interpolation arithmetic.
    pub fn properties(&self, hu: StandardHu) -> KwaversResult<CtAcousticProperties> {
        if hu <= self.points[0].hu {
            return Ok(self.points[0].properties);
        }
        if hu >= self.points[3].hu {
            return Ok(self.points[3].properties);
        }
        for pair in self.points.windows(2) {
            let [left, right] = pair else { continue };
            if hu == right.hu {
                return Ok(right.properties);
            }
            if hu < right.hu {
                let weight = hu
                    .checked_difference(left.hu)
                    .zip(right.hu.checked_difference(left.hu))
                    .and_then(|(x, width)| x.checked_ratio(width))
                    .ok_or_else(|| {
                        KwaversError::InvalidInput("Invalid CT interpolation interval".into())
                    })?;
                let result = left.properties.interpolate(right.properties, weight);
                if !result.is_valid() {
                    return Err(KwaversError::InvalidInput(
                        "Nonrepresentable CT material interpolation".into(),
                    ));
                }
                return Ok(result);
            }
        }
        Err(KwaversError::InvalidInput(
            "CT coordinate not covered by calibration".into(),
        ))
    }

    /// Decode a raw standard-HU scalar at an array or foreign-language boundary.
    ///
    /// # Errors
    /// Rejects nonfinite HU and invalid interpolation.
    pub fn properties_from_hu(&self, hu: f64) -> KwaversResult<CtAcousticProperties> {
        let hu = StandardHu::try_from_hu(hu)
            .ok_or_else(|| KwaversError::InvalidInput("CT HU must be finite".into()))?;
        self.properties(hu)
    }

    /// Scalar density at a legacy numerical boundary, in kg/m³.
    /// Invalid input yields NaN, not a fabricated material.
    #[must_use]
    pub fn density(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.density.into_base())
    }

    /// Scalar velocity at a legacy numerical boundary, in m/s.
    #[must_use]
    pub fn sound_speed(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.sound_speed.into_base())
    }

    /// Bounded positive-HU interpolation fraction (not a measured porosity).
    #[must_use]
    pub fn bone_fraction(&self, hu: f64) -> f64 {
        if !hu.is_finite() {
            return f64::NAN;
        }
        (hu / self.points[3].hu.into_hu()).clamp(0.0, 1.0)
    }

    /// Legacy reference-loss wire value in dB/cm at 1 MHz.
    #[must_use]
    pub fn absorption(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu).map_or(f64::NAN, |p| {
            reference_loss_to_decibels_per_centimetre(p.reference_loss)
        })
    }

    /// Scalar loss exponent at a numerical boundary.
    #[must_use]
    pub fn power_law_exponent(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.loss_exponent.into_base())
    }

    /// Scalar B/A at a numerical boundary.
    #[must_use]
    pub fn nonlinearity(&self, hu: f64) -> f64 {
        self.properties_from_hu(hu)
            .map_or(f64::NAN, |p| p.nonlinearity.into_base())
    }

    /// Absorbed share of this profile's stored reference loss.
    ///
    /// Propagation stores `α(HU)` from [`Self::properties`]. Heat must use
    /// `α_abs = fraction · α` of that same `α` (kwavers #1726). On the
    /// water–cortical segment
    /// `α(φ) = (1−φ) α_water + φ α_cortical` with
    /// `φ = (HU − HU_water) / (HU_cortical − HU_water)`, and the fraction is
    /// `α_abs(φ) / α(φ)` for the endpoint shares `soft_fraction` and
    /// `bone_fraction`. Those shares are the heating contract (1 and 0.28 on
    /// the reference set; a Kosciessa bracket replaces them) and they weight
    /// this profile's own anchor losses. At and below the water anchor every
    /// anchor is soft tissue, so the share is `soft_fraction`. At and above
    /// the cortical anchor the share is `bone_fraction`.
    #[must_use]
    pub fn absorption_fraction(&self, hu: f64, soft_fraction: f64, bone_fraction: f64) -> f64 {
        if !hu.is_finite() || !soft_fraction.is_finite() || !bone_fraction.is_finite() {
            return f64::NAN;
        }
        let water_hu = self.points[2].hu.into_hu();
        let cortical_hu = self.points[3].hu.into_hu();
        if hu <= water_hu {
            return soft_fraction;
        }
        if hu >= cortical_hu {
            return bone_fraction;
        }
        let width = cortical_hu - water_hu;
        if width == 0.0 {
            return soft_fraction;
        }
        let weight = (hu - water_hu) / width;
        attenuation_weighted_fraction(
            weight,
            self.points[2].properties.reference_loss.into_base(),
            self.points[3].properties.reference_loss.into_base(),
            soft_fraction,
            bone_fraction,
        )
    }
}

impl Default for CranialHuProfile {
    fn default() -> Self {
        let point = |hu, density, speed, loss, exponent, ba| CtCalibrationPoint {
            hu: StandardHu::try_from_hu(hu).expect("finite reference coordinate"),
            properties: CtAcousticProperties {
                density: MassDensity::from_base(density),
                sound_speed: Velocity::from_base(speed),
                reference_loss: reference_loss_from_decibels_per_centimetre(loss),
                loss_exponent: Dimensionless::from_base(exponent),
                nonlinearity: Dimensionless::from_base(ba),
            },
        };
        // Lossless air is a declared interface-test approximation, not an
        // atmospheric absorption law. B/A = gamma - 1 for ideal diatomic gas.
        Self {
            points: [
                point(
                    REFERENCE_AIR_HU,
                    DENSITY_AIR,
                    SOUND_SPEED_AIR,
                    0.0,
                    2.0,
                    0.4,
                ),
                point(
                    REFERENCE_FAT_HU,
                    904.0,
                    1450.0,
                    ACOUSTIC_ABSORPTION_BRAIN,
                    SOFT_TISSUE_ABSORPTION_POWER_Y,
                    B_OVER_A_SOFT_TISSUE,
                ),
                point(
                    0.0,
                    DENSITY_WATER_NOMINAL,
                    SOUND_SPEED_WATER_SIM,
                    ACOUSTIC_ABSORPTION_BRAIN,
                    SOFT_TISSUE_ABSORPTION_POWER_Y,
                    B_OVER_A_SOFT_TISSUE,
                ),
                point(
                    1500.0,
                    2100.0,
                    2900.0,
                    ACOUSTIC_ABSORPTION_SKULL_MIN,
                    1.0,
                    B_OVER_A_BONE,
                ),
            ],
        }
    }
}

#[cfg(test)]
mod cranial_profile_tests {
    use super::*;
    use aequitas::systems::si::quantities::{Frequency, Length};

    fn near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected}"
        );
    }

    #[test]
    fn representative_standard_hu_regressions() {
        let model = CranialHuProfile::default();
        for (hu, rho, c) in [
            (-1024.0, 1.204, 343.0),
            (-1000.0, 1.204, 343.0),
            (-980.0, 1.204, 343.0),
            (-950.0, 1.204, 343.0),
            (-800.0, 160.520_941_176_470_61, 538.352_941_176_470_6),
            (-100.0, 904.0, 1450.0),
            (0.0, 1000.0, 1500.0),
            (50.0, 1_036.666_666_666_666_7, 1_546.666_666_666_666_7),
            (299.0, 1_219.266_666_666_666_7, 1_779.066_666_666_666_6),
            (301.0, 1_220.733_333_333_333_3, 1_780.933_333_333_333_4),
            (1000.0, 1_733.333_333_333_333_3, 2_433.333_333_333_333),
            (1500.0, 2100.0, 2900.0),
            (2000.0, 2100.0, 2900.0),
            (31_743.0, 2100.0, 2900.0),
        ] {
            let properties = model.properties_from_hu(hu).expect("valid fixture");
            near(properties.density.into_base(), rho, 1e-9);
            near(properties.sound_speed.into_base(), c, 1e-9);
        }
    }

    #[test]
    fn continuity_and_scanner_override() {
        let model = CranialHuProfile::default();
        for anchor in [-950.0, -100.0, 0.0, 300.0, 1500.0] {
            near(
                model.density(anchor - 1e-6),
                model.density(anchor + 1e-6),
                1e-5,
            );
            near(
                model.sound_speed(anchor - 1e-6),
                model.sound_speed(anchor + 1e-6),
                1e-5,
            );
        }
        let mut points = *model.points();
        points[3].properties.sound_speed = Velocity::from_base(3100.0);
        let scanner = CranialHuProfile::new(points).expect("valid scanner");
        near(scanner.sound_speed(3000.0), 3100.0, 1e-9);
        points[3].properties.density = MassDensity::from_base(-1.0);
        assert!(CranialHuProfile::new(points).is_err());
        assert!(model.properties_from_hu(f64::NAN).is_err());
    }

    #[test]
    fn physical_water_air_transmission_and_slab() {
        let model = CranialHuProfile::default();
        let water = model.properties_from_hu(0.0).expect("water");
        let air = model.properties_from_hu(-1000.0).expect("air");
        let ratio: Dimensionless = air.impedance() / water.impedance();
        let r = ratio.into_base();
        let transmitted = 4.0 * r / (1.0 + r).powi(2);
        let reflected = ((r - 1.0) / (r + 1.0)).powi(2);
        near(transmitted, 0.001_100_652_531_669_478_8, 1e-12);
        near(transmitted + reflected, 1.0, 1e-12);
        for (f, expected) in [
            (220e3, 3.164_425_750_646_138_6e-7),
            (500e3, 1.181_396_578_169_546_7e-6),
            (1e6, 3.973_161_723_878_772_4e-7),
        ] {
            let phase: Dimensionless =
                Frequency::from_base(f) * Length::from_base(0.002) / air.sound_speed;
            let q = 2.0 * core::f64::consts::PI * phase.into_base();
            let slab = 1.0 / (1.0 + 0.25 * (r - r.recip()).powi(2) * q.sin().powi(2));
            near(slab, expected, 1e-12);
        }
    }

    #[test]
    fn lossless_cortical_slab_reference_transmission() {
        let model = CranialHuProfile::default();
        let water = model.properties_from_hu(0.0).expect("water");
        let bone = model.properties_from_hu(1500.0).expect("bone");
        let r = (bone.impedance() / water.impedance()).into_base();
        let transit = Length::from_base(0.006) / bone.sound_speed;
        near(transit.into_base(), 2.068_965_517_241_379e-6, 1e-15);
        for (f, expected) in [
            (220e3, 0.780_694_969_574_605_9),
            (500e3, 0.856_141_686_786_373_9),
            (1e6, 0.609_360_951_317_980_1),
        ] {
            let cycles: Dimensionless = Frequency::from_base(f) * transit;
            let q = 2.0 * core::f64::consts::PI * cycles.into_base();
            let slab = 1.0 / (1.0 + 0.25 * (r - r.recip()).powi(2) * q.sin().powi(2));
            near(slab, expected, 1e-12);
        }
    }

    #[test]
    fn effective_loss_and_exponent_are_typed_and_bounded() {
        let model = CranialHuProfile::default();
        let air = model.properties_from_hu(-1000.0).expect("air");
        near(air.reference_loss.into_base(), 0.0, 1e-12);
        let water = model.properties_from_hu(0.0).expect("water");
        let bone = model.properties_from_hu(1500.0).expect("bone");
        let mid = model.properties_from_hu(750.0).expect("midpoint");
        near(
            mid.reference_loss.into_base(),
            (water.reference_loss.into_base() + bone.reference_loss.into_base()) / 2.0,
            1e-12,
        );
        near(mid.loss_exponent.into_base(), 1.05, 1e-12);
    }
}
