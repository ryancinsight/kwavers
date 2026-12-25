use super::{ConservationResults, NumericalValidator};
use kwavers_core::error::{KwaversError, SystemError};

impl NumericalValidator {
    /// Validate conservation.
    ///
    /// Runtime conservation measurement requires stepping an active solver and
    /// accumulating conserved quantities via `ConservationMonitor`. This suite
    /// does not yet execute a solver loop, so it returns
    /// [`SystemError::FeatureNotAvailable`] rather than fabricated literals.
    ///
    /// # Errors
    /// - Always returns [`KwaversError::System`] with
    ///   [`SystemError::FeatureNotAvailable`] until solver stepping is wired.
    pub(super) fn validate_conservation(
        &self,
    ) -> Result<ConservationResults, Box<dyn std::error::Error>> {
        Err(Box::new(KwaversError::System(
            SystemError::FeatureNotAvailable {
                feature: "NumericalValidator::validate_conservation".to_owned(),
                reason: "Runtime solver stepping with ConservationMonitor is not wired; refusing to return fabricated conservation error literals".to_owned(),
            },
        )))
    }
}
