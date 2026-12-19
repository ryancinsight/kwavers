//! Reactive Oxygen Species (ROS) types

/// Enumeration of reactive oxygen species
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ROSSpecies {
    /// Hydroxyl radical (•OH) - most reactive
    HydroxylRadical,
    /// Hydrogen peroxide (H₂O₂)
    HydrogenPeroxide,
    /// Superoxide anion (O₂•⁻)
    Superoxide,
    /// Singlet oxygen (¹O₂)
    SingletOxygen,
    /// Ozone (O₃)
    Ozone,
    /// Hydroperoxyl radical (HO₂•)
    HydroperoxylRadical,
    /// Atomic oxygen (O)
    AtomicOxygen,
    /// Atomic hydrogen (H)
    AtomicHydrogen,
    /// Peroxynitrite (ONOO⁻)
    Peroxynitrite,
    /// Nitric oxide (NO)
    NitricOxide,
    /// Nitrogen dioxide (NO₂)
    NitrogenDioxide,
}

impl ROSSpecies {
    /// All tracked species, in dense state-vector order.
    pub const ALL: [Self; 11] = [
        Self::HydroxylRadical,
        Self::HydrogenPeroxide,
        Self::Superoxide,
        Self::SingletOxygen,
        Self::Ozone,
        Self::HydroperoxylRadical,
        Self::AtomicOxygen,
        Self::AtomicHydrogen,
        Self::Peroxynitrite,
        Self::NitricOxide,
        Self::NitrogenDioxide,
    ];

    /// Index into the dense state vector.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::HydroxylRadical => 0,
            Self::HydrogenPeroxide => 1,
            Self::Superoxide => 2,
            Self::SingletOxygen => 3,
            Self::Ozone => 4,
            Self::HydroperoxylRadical => 5,
            Self::AtomicOxygen => 6,
            Self::AtomicHydrogen => 7,
            Self::Peroxynitrite => 8,
            Self::NitricOxide => 9,
            Self::NitrogenDioxide => 10,
        }
    }
}
