//! Explicit capability contract for the specialized pressure-only recurrence.

use crate::forward::pstd::config::{BoundaryConfig, KSpaceMethod, PSTDConfig};
use crate::geometry::SolverGeometry;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_medium::Medium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_source::GridSource;

pub(super) fn validate(
    config: &PSTDConfig,
    medium: &dyn Medium,
    source: &GridSource,
) -> KwaversResult<()> {
    if config.kspace_method != KSpaceMethod::KSpaceSecondOrder {
        return Ok(());
    }
    let unsupported = if !medium.is_homogeneous() {
        Some("heterogeneous media")
    } else if !matches!(config.absorption_mode, AbsorptionMode::Lossless) {
        Some("absorption")
    } else if config.nonlinearity {
        Some("nonlinear acoustics")
    } else if !matches!(config.boundary, BoundaryConfig::None) {
        Some("absorbing boundaries")
    } else if config.geometry != SolverGeometry::Cartesian3D {
        Some("non-Cartesian geometry")
    } else if config.anti_aliasing.enabled {
        Some("anti-aliasing filters")
    } else if source.u0.is_some() {
        Some("initial particle velocity")
    } else if source.u_tone.is_some() {
        Some("grid velocity tones")
    } else if source.p_mask.is_some()
        || source.p_signal.is_some()
        || source.u_mask.is_some()
        || source.u_signal.is_some()
    {
        Some("time-varying sources")
    } else {
        None
    };
    if let Some(feature) = unsupported {
        return Err(KwaversError::FeatureNotAvailable(format!(
            "KSpaceSecondOrder does not support {feature}; select KSpaceFirstOrder"
        )));
    }
    Ok(())
}
