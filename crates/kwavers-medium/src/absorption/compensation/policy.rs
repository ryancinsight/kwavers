//! Backward-march absorption policy: the adjoint (attenuate) or the
//! band-limited inverse (compensate).

use super::AbsorptionCompensation;

/// How an absorption sub-step acts during a backward (time-reversal) march,
/// e.g. the KZK axial march with `PropagationDirection::Backward`.
///
/// Forward marches always attenuate by `exp(−α(f)·Δz)`; this policy only
/// changes backward sub-steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BackwardAbsorption {
    /// Attenuate by `exp(−α(f)·|Δz|)` exactly as going forward: the adjoint of
    /// the forward absorption operator (behaviour before #1841). A source
    /// back-propagated this way comes out weaker by `exp(−α(f)·L)`.
    Attenuate,
    /// Undo the forward absorption with the band-limited inverse gain
    /// described in [`AbsorptionCompensation`] (default).
    Compensate(AbsorptionCompensation),
}

impl Default for BackwardAbsorption {
    fn default() -> Self {
        Self::Compensate(AbsorptionCompensation::default())
    }
}
