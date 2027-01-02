//! Calibration procedures for flexible array geometries.
//!
//! Provides methods for calibrating and tracking flexible transducer arrays,
//! including self-calibration and external tracking integration.

pub mod manager;
pub mod types;

pub use manager::CalibrationManager;
pub use types::{CalibrationData, CalibrationQualityMetrics, GeometrySnapshot};

/// Tracking uses the same quantity identity as Horae and Tyche.
pub use aequitas_tracking::systems::si::{
    quantities::{Dimensionless, Length, Position, Time},
    units,
};
pub use horae::time::Instant;

/// A point in the calibration frame, in x, y, z order.
pub type Point = [Position<f64>; 3];

/// The prior is defined at zero seconds on the calibration clock.
///
/// # Panics
/// Panics only if Horae rejects the fixed finite instant at zero seconds,
/// which its constructor guarantees to accept. No caller input is involved.
#[must_use]
pub fn calibration_epoch() -> Instant<f64> {
    Instant::new(Time::from_base(0.0)).expect("zero is a finite instant")
}
