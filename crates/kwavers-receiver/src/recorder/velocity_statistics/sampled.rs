//! Sampled velocity statistics at discrete sensor positions.

use leto::Array1;

/// Velocity statistics sampled at specific sensor positions.
///
/// Each field is a 1-D array of length `n_sensors`.  Units are m/s throughout.
#[derive(Debug, Clone)]
pub struct SampledVelocityStats {
    /// Maximum ux at each sensor  [m/s]
    pub ux_max: Array1<f64>,
    /// Minimum ux at each sensor  [m/s]
    pub ux_min: Array1<f64>,
    /// RMS ux at each sensor  [m/s]
    pub ux_rms: Array1<f64>,
    /// Maximum uy at each sensor  [m/s]
    pub uy_max: Array1<f64>,
    /// Minimum uy at each sensor  [m/s]
    pub uy_min: Array1<f64>,
    /// RMS uy at each sensor  [m/s]
    pub uy_rms: Array1<f64>,
    /// Maximum uz at each sensor  [m/s]
    pub uz_max: Array1<f64>,
    /// Minimum uz at each sensor  [m/s]
    pub uz_min: Array1<f64>,
    /// RMS uz at each sensor  [m/s]
    pub uz_rms: Array1<f64>,
}

impl SampledVelocityStats {
    /// Number of sensors.
    #[must_use]
    pub fn num_sensors(&self) -> usize {
        self.ux_max.len()
    }
}

/// Per-component velocity statistics sampled at specific sensor positions.
///
/// Unlike [`SampledVelocityStats`], each field is optional so callers that
/// request only a subset of axes (e.g. `ux_max`/`ux_min`/`ux_rms`) receive
/// those statistics without needing all three axes initialised.
/// Units are m/s throughout.
#[derive(Debug, Clone, Default)]
pub struct PartialSampledVelocityStats {
    /// Maximum ux at each sensor  [m/s]
    pub ux_max: Option<Array1<f64>>,
    /// Minimum ux at each sensor  [m/s]
    pub ux_min: Option<Array1<f64>>,
    /// RMS ux at each sensor  [m/s]
    pub ux_rms: Option<Array1<f64>>,
    /// Maximum uy at each sensor  [m/s]
    pub uy_max: Option<Array1<f64>>,
    /// Minimum uy at each sensor  [m/s]
    pub uy_min: Option<Array1<f64>>,
    /// RMS uy at each sensor  [m/s]
    pub uy_rms: Option<Array1<f64>>,
    /// Maximum uz at each sensor  [m/s]
    pub uz_max: Option<Array1<f64>>,
    /// Minimum uz at each sensor  [m/s]
    pub uz_min: Option<Array1<f64>>,
    /// RMS uz at each sensor  [m/s]
    pub uz_rms: Option<Array1<f64>>,
}

impl From<SampledVelocityStats> for PartialSampledVelocityStats {
    fn from(full: SampledVelocityStats) -> Self {
        Self {
            ux_max: Some(full.ux_max),
            ux_min: Some(full.ux_min),
            ux_rms: Some(full.ux_rms),
            uy_max: Some(full.uy_max),
            uy_min: Some(full.uy_min),
            uy_rms: Some(full.uy_rms),
            uz_max: Some(full.uz_max),
            uz_min: Some(full.uz_min),
            uz_rms: Some(full.uz_rms),
        }
    }
}
