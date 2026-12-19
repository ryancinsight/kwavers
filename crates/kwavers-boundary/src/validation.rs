//! Validation errors shared by the FEM and BEM boundary managers.

use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_math::fft::Complex64;

/// `ValidationError::InvalidParameter` for `parameter`.
pub(crate) fn invalid_parameter(parameter: &str, reason: impl Into<String>) -> KwaversError {
    KwaversError::Validation(ValidationError::InvalidParameter {
        parameter: parameter.to_owned(),
        reason: reason.into(),
    })
}

/// Reject a boundary node outside a system of dimension `size`.
pub(crate) fn validate_node(node: usize, size: usize) -> KwaversResult<()> {
    if node < size {
        Ok(())
    } else {
        Err(invalid_parameter(
            "node_idx",
            format!("Boundary node index {node} is outside system dimension {size}"),
        ))
    }
}

/// Reject a non-finite complex boundary coefficient named `parameter`.
pub(crate) fn validate_finite(parameter: &str, value: Complex64) -> KwaversResult<()> {
    if value.re.is_finite() && value.im.is_finite() {
        Ok(())
    } else {
        Err(invalid_parameter(
            parameter,
            format!("Boundary {parameter} must be finite, got {value}"),
        ))
    }
}
