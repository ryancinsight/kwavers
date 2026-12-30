//! Data types for flexible array calibration.

use super::{Dimensionless, Instant, Point};
use aequitas_tracking::systems::si::quantities::{Angle, Length};
use tyche_core::uncertainty::kalman::si::{AxisCovariance, Motion};

/// Calibration data storage
#[derive(Debug, Clone)]
pub struct CalibrationData {
    /// Time-dependent geometry snapshots
    pub geometry_history: Vec<GeometrySnapshot>,
    /// Calibration quality metrics
    pub quality_metrics: CalibrationQualityMetrics,
    /// Reference configuration
    pub reference_geometry: Option<Vec<Point>>,
}

/// Geometry snapshot at a specific time
#[derive(Debug, Clone)]
pub struct GeometrySnapshot {
    /// Timestamp
    pub timestamp: Instant<f64>,
    /// Element positions [`n_elements` x 3]
    pub positions: Vec<Point>,
    /// Confidence scores per element
    pub confidence: Vec<Dimensionless<f64>>,
}

/// Calibration quality metrics
#[derive(Debug, Clone)]
pub struct CalibrationQualityMetrics {
    /// Position uncertainty (meters)
    pub position_uncertainty: Length<f64>,
    /// Orientation uncertainty (radians)
    pub orientation_uncertainty: Angle<f64>,
    /// Overall calibration confidence [0, 1]
    pub confidence: Dimensionless<f64>,
}

/// All axes share an identical prior, noise and observation schedule.
/// The spare buffer makes a failed frame atomic without per-frame state allocation.
#[derive(Debug, Clone)]
pub(super) struct KalmanState {
    pub(super) tracks: Vec<Motion<f64, 3>>,
    pub(super) spare: Vec<Motion<f64, 3>>,
    pub(super) covariance: AxisCovariance<f64>,
}
