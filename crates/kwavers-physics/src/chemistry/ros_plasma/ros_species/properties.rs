//! Physiochemical properties of Reactive Oxygen Species

use super::types::ROSSpecies;

impl ROSSpecies {
    /// Get the name of the species
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::HydroxylRadical => "•OH",
            Self::HydrogenPeroxide => "H₂O₂",
            Self::Superoxide => "O₂•⁻",
            Self::SingletOxygen => "¹O₂",
            Self::Ozone => "O₃",
            Self::HydroperoxylRadical => "HO₂•",
            Self::AtomicOxygen => "O",
            Self::AtomicHydrogen => "H",
            Self::Peroxynitrite => "ONOO⁻",
            Self::NitricOxide => "NO",
            Self::NitrogenDioxide => "NO₂",
        }
    }

    /// Get the diffusion coefficient in water at 25°C (m²/s)
    #[must_use]
    pub fn diffusion_coefficient(&self) -> f64 {
        match self {
            Self::HydroxylRadical => 2.3e-9,
            Self::HydrogenPeroxide => 1.4e-9,
            Self::Superoxide => 1.75e-9,
            Self::SingletOxygen => 2.0e-9,
            Self::Ozone => 1.6e-9,
            Self::HydroperoxylRadical => 2.0e-9,
            Self::AtomicOxygen => 2.5e-9,
            Self::AtomicHydrogen => 7.0e-9,
            Self::Peroxynitrite => 1.0e-9,   // Approximate
            Self::NitricOxide => 2.21e-9,    // Zacharia & Deen (2005), 25°C
            Self::NitrogenDioxide => 1.2e-9, // Approximate
        }
    }

    /// Representative reduction potentials (V vs SHE); values refer to
    /// different couples and must not be used as a species-only redox ranking.
    /// NO: Bartberger et al. (2002); ONOO-: Koppenol et al. (1992).
    /// A fully typed redox-couple catalog is a separate qualification step.
    #[must_use]
    pub fn reduction_potential(&self) -> f64 {
        match self {
            Self::HydroxylRadical => 2.80, // Strongest oxidant
            Self::HydrogenPeroxide => 1.78,
            Self::Superoxide => -0.33, // Can act as reductant
            Self::SingletOxygen => 0.65,
            Self::Ozone => 2.07,
            Self::HydroperoxylRadical => 1.50,
            Self::AtomicOxygen => 2.42,
            Self::AtomicHydrogen => -2.30, // Strong reductant
            Self::Peroxynitrite => 1.40,   // ONOO- + 2H+ + e- -> NO2 radical + H2O (formal, pH 7)
            Self::NitricOxide => -0.80,    // NO + e- -> triplet NO-
            Self::NitrogenDioxide => 1.05, // Oxidant
        }
    }
}
