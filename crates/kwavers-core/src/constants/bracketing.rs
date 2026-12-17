//! Medium-property uncertainty bracketing sets (kwavers #1728).
//!
//! Kosciessa et al. (2026), "Impact of acoustic property uncertainty on
//! transcranial ultrasound simulation" (bioRxiv
//! 10.64898/2026.10.30.763065), compiled literature bounds for seven skull
//! and brain properties, varied each in PRESTUS/k-Wave and BabelBrain, and
//! found the *direction* of each property's effect consistent across both
//! platforms and (with one exception) across skull thickness. Per-property
//! extremes can therefore be combined into bracketing property sets:
//!
//! - **Liberal** — high brain intensity, low skull heating;
//! - **Default** — the compiled central values;
//! - **Conservative** — low brain intensity, high skull heating.
//!
//! Skull attenuation alone brackets peak brain intensity roughly threefold
//! across the compiled range. PRESTUS (Donders Institute) ships these sets
//! as an uncertainty mode; the values below are the PRESTUS-implemented form
//! of the paper's compilation. PRESTUS itself labels the ranges
//! "experimental … informed by published literature but should not be
//! interpreted as formally validated bounds" — the same caution applies
//! here.
//!
//! The variants are *not* "all properties high" vs "all properties low":
//! each property sits at the extreme that pushes the exposure metrics in
//! the bracket direction (e.g. conservative skull pairs the highest
//! attenuation with absorption fraction 1.00 and the lowest specific heat,
//! maximising skull temperature rise per unit incident energy).

/// A named medium-property bracket variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PropertyBracket {
    /// High brain intensity, low skull heating.
    Liberal,
    /// Compiled central values.
    Default,
    /// Low brain intensity, high skull heating.
    Conservative,
}

impl PropertyBracket {
    /// All three variants, in Liberal / Default / Conservative order.
    pub const ALL: [PropertyBracket; 3] = [
        PropertyBracket::Liberal,
        PropertyBracket::Default,
        PropertyBracket::Conservative,
    ];

    /// The skull property set for this variant.
    #[must_use]
    pub const fn skull(self) -> TissuePropertySet {
        match self {
            PropertyBracket::Liberal => SKULL_LIBERAL,
            PropertyBracket::Default => SKULL_DEFAULT,
            PropertyBracket::Conservative => SKULL_CONSERVATIVE,
        }
    }

    /// The brain property set for this variant.
    #[must_use]
    pub const fn brain(self) -> TissuePropertySet {
        match self {
            PropertyBracket::Liberal => BRAIN_LIBERAL,
            PropertyBracket::Default => BRAIN_DEFAULT,
            PropertyBracket::Conservative => BRAIN_CONSERVATIVE,
        }
    }
}

/// One tissue's property set under a bracket variant.
///
/// Attenuation follows the power law α = α₀ · f^y with α₀ in
/// dB/(cm·MHz^y). `absorption_fraction` is the absorbed share of total
/// attenuation (kwavers #1726): propagation uses total α; heat-source and
/// absorbed-power paths use `absorption_fraction · α`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TissuePropertySet {
    /// Sound speed [m/s].
    pub sound_speed: f64,
    /// Density [kg/m³].
    pub density: f64,
    /// Attenuation prefactor α₀ [dB/(cm·MHz^y)].
    pub attenuation: f64,
    /// Power-law exponent y (dimensionless).
    pub attenuation_power: f64,
    /// Thermal conductivity [W/(m·K)].
    pub thermal_conductivity: f64,
    /// Specific heat capacity [J/(kg·K)].
    pub specific_heat: f64,
    /// Perfusion [mL/min/kg].
    pub perfusion: f64,
    /// Absorbed share of total attenuation (dimensionless, [0, 1]).
    pub absorption_fraction: f64,
}

/// Skull, liberal: low attenuation and low impedance (fast transmission),
/// low absorption fraction and high specific heat (little skull heating).
pub const SKULL_LIBERAL: TissuePropertySet = TissuePropertySet {
    sound_speed: 2257.0,
    density: 1178.0,
    attenuation: 6.9,
    attenuation_power: 1.0,
    thermal_conductivity: 0.32,
    specific_heat: 2626.0,
    perfusion: 30.0,
    absorption_fraction: 0.16,
};

/// Skull, default: the compiled central set (also the audited homogeneous
/// skull defaults of kwavers #1727).
pub const SKULL_DEFAULT: TissuePropertySet = TissuePropertySet {
    sound_speed: 2800.0,
    density: 1850.0,
    attenuation: 13.3,
    attenuation_power: 1.0,
    thermal_conductivity: 0.32,
    specific_heat: 1793.0,
    perfusion: 20.0,
    absorption_fraction: 0.28,
};

/// Skull, conservative: high attenuation (little energy reaches the brain),
/// absorption fraction 1.00 and low specific heat (maximal skull heating).
pub const SKULL_CONSERVATIVE: TissuePropertySet = TissuePropertySet {
    sound_speed: 2822.0,
    density: 1908.0,
    attenuation: 24.4,
    attenuation_power: 1.0,
    thermal_conductivity: 0.31,
    specific_heat: 1313.0,
    perfusion: 10.0,
    absorption_fraction: 1.00,
};

/// Brain, liberal.
pub const BRAIN_LIBERAL: TissuePropertySet = TissuePropertySet {
    sound_speed: 1568.0,
    density: 1046.0,
    attenuation: 0.36,
    attenuation_power: 1.0,
    thermal_conductivity: 0.55,
    specific_heat: 3696.0,
    perfusion: 809.0,
    absorption_fraction: 1.00,
};

/// Brain, default.
pub const BRAIN_DEFAULT: TissuePropertySet = TissuePropertySet {
    sound_speed: 1546.0,
    density: 1046.0,
    attenuation: 0.59,
    attenuation_power: 1.2,
    thermal_conductivity: 0.51,
    specific_heat: 3630.0,
    perfusion: 559.0,
    absorption_fraction: 1.00,
};

/// Brain, conservative.
pub const BRAIN_CONSERVATIVE: TissuePropertySet = TissuePropertySet {
    sound_speed: 1520.0,
    density: 1046.0,
    attenuation: 0.94,
    attenuation_power: 1.0,
    thermal_conductivity: 0.48,
    specific_heat: 3583.0,
    perfusion: 196.0,
    absorption_fraction: 0.80,
};

#[cfg(test)]
mod tests {
    use super::*;

    // The bracket only means something if the variants are assembled in the
    // paper's per-metric directions: skull attenuation and absorption
    // fraction rise Liberal → Conservative; skull specific heat falls.
    #[test]
    fn skull_variants_follow_the_paper_directions() {
        let (l, d, c) = (
            PropertyBracket::Liberal.skull(),
            PropertyBracket::Default.skull(),
            PropertyBracket::Conservative.skull(),
        );
        assert!(l.attenuation < d.attenuation && d.attenuation < c.attenuation);
        assert!(
            l.absorption_fraction < d.absorption_fraction
                && d.absorption_fraction < c.absorption_fraction
        );
        assert!(l.specific_heat > d.specific_heat && d.specific_heat > c.specific_heat);
        // Every fraction is a physical share.
        for set in [l, d, c] {
            assert!((0.0..=1.0).contains(&set.absorption_fraction));
        }
    }

    #[test]
    fn brain_variants_follow_the_paper_directions() {
        let (l, d, c) = (
            PropertyBracket::Liberal.brain(),
            PropertyBracket::Default.brain(),
            PropertyBracket::Conservative.brain(),
        );
        assert!(l.attenuation < d.attenuation && d.attenuation < c.attenuation);
        assert!(l.perfusion > d.perfusion && d.perfusion > c.perfusion);
        for set in [l, d, c] {
            assert!((0.0..=1.0).contains(&set.absorption_fraction));
        }
    }

    // The default skull set coincides with the audited homogeneous skull
    // defaults of kwavers #1727 (2800 m/s, 13.3 dB/(cm·MHz), 1793 J/(kg·K))
    // — pinned as literals here so the two issues cannot drift apart
    // silently; #1727 pins the same literals from its side.
    #[test]
    fn default_skull_matches_audited_defaults() {
        let d = PropertyBracket::Default.skull();
        assert_eq!(d.sound_speed, 2800.0);
        assert_eq!(d.attenuation, 13.3);
        assert_eq!(d.specific_heat, 1793.0);
        assert_eq!(d.density, 1850.0);
    }
}
