//! Conservation mode selector for conservative interpolation.

/// Physical quantity to conserve during grid-to-grid field transfer.
///
/// All modes use the same scalar cell-average operator. Pass the density
/// of the requested quantity, one component at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConservationMode {
    /// Conserve mass: ∫ρ dV = const.
    Mass,
    /// Conserve energy: ∫E dV = const.
    Energy,
    /// Conserve momentum: ∫ρu dV = const.
    Momentum,
    /// Conserve all quantities (mass, energy, momentum).
    All,
    /// Unspecified quantity. The overlap rule still applies.
    None,
}
