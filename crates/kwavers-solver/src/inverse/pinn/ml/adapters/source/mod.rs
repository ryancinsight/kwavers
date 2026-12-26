//! PINN Source Adapter Layer.
//!
//! Bridges `domain::source` types to PINN-specific representations,
//! eliminating duplication while maintaining SSOT principles.
//!
//! ## Architecture
//!
//! ```text
//! Domain Layer (SSOT)         Adapter Layer              PINN Layer
//! ┌─────────────────┐        ┌──────────────┐        ┌──────────────┐
//! │ domain::source  │───────►│ PinnSource   │───────►│ PhysicsDomain│
//! │ domain::signal  │        │ Adapter      │        │ Boundary Spec│
//! └─────────────────┘        └──────────────┘        └──────────────┘
//! ```

use kwavers_core::constants::numerical::TWO_PI;
#[cfg(test)]
mod tests;

use kwavers_source::{types::SourceFocalProperties as DomainFocalProperties, Source, SourceField};
use std::sync::Arc;

/// Acoustic source specification for PINN training.
///
/// Lightweight adapter over `domain::source::Source` that extracts
/// the information needed for PINN boundary conditions and source terms.
#[derive(Debug, Clone)]
pub struct PinnAcousticSource {
    /// Reference position for the source (extracted from domain source).
    pub position: (f64, f64, f64),
    /// Source classification for PINN physics.
    pub source_class: PinnSourceClass,
    /// Frequency (Hz) — extracted from signal.
    pub frequency: f64,
    /// Peak amplitude — extracted from signal/source.
    pub amplitude: f64,
    /// Phase offset (radians).
    pub phase: f64,
    /// Optional focal properties.
    pub focal_properties: Option<PinnSourceFocalProperties>,
}

/// PINN-specific source classification.
///
/// Maps domain source types to physics-informed boundary conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinnSourceClass {
    /// Point pressure source (monopole).
    Monopole,
    /// Velocity source (dipole).
    Dipole,
    /// Distributed source with focal point.
    Focused,
    /// Distributed source without focal point.
    Distributed,
}

/// Focal properties for focused sources (PINN adapter type).
///
/// Simplified version for PINN boundary conditions.
/// Complete focal properties are in `domain::source::SourceFocalProperties`.
#[derive(Debug, Clone, Copy)]
pub struct PinnSourceFocalProperties {
    /// Focal length (m).
    pub focal_length: f64,
    /// Spot size at focus (m) — beam waist or FWHM.
    pub spot_size: f64,
    /// F-number (dimensionless).
    pub f_number: Option<f64>,
    /// Focal gain (dimensionless).
    pub focal_gain: Option<f64>,
}

impl From<DomainFocalProperties> for PinnSourceFocalProperties {
    fn from(props: DomainFocalProperties) -> Self {
        Self {
            focal_length: props.focal_depth,
            spot_size: props.spot_size,
            f_number: props.f_number,
            focal_gain: props.focal_gain,
        }
    }
}

impl PinnAcousticSource {
    /// Create PINN source adapter from domain source.
    ///
    /// Extracts relevant information for PINN physics specifications.
    ///
    /// Positions are streamed through [`Source::for_each_position`]: only the
    /// first position and the total count are needed, so built-in sources
    /// that override the visitor contribute no intermediate position `Vec`.
    ///
    /// # Errors
    /// - Returns [`AdapterError::NoSourcePositions`] if the source has no positions.
    ///
    pub fn from_domain_source(source: &dyn Source, time_sample: f64) -> Result<Self, AdapterError> {
        let mut first_position = None;
        let mut position_count = 0usize;
        source.for_each_position(&mut |position| {
            if first_position.is_none() {
                first_position = Some(position);
            }
            position_count += 1;
        });
        let Some(position) = first_position else {
            return Err(AdapterError::NoSourcePositions);
        };

        let source_class = Self::classify_source(source, position_count);

        let signal = source.signal();
        let frequency = signal.frequency(time_sample);
        let phase = signal.phase(time_sample);

        // Estimate peak amplitude by sampling over the signal duration (or one period
        // for continuous waves) so delayed/windowed tone bursts and sweeps are not
        // sampled outside their support by solving sin(2πf·t + φ) = 1.
        let window_s = signal
            .duration()
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or_else(|| {
                if frequency.is_finite() && frequency > 0.0 {
                    1.0 / frequency
                } else {
                    0.0
                }
            });
        let amplitude = if window_s > 0.0 {
            let sample_peak = |t_lo: f64, t_hi: f64| -> f64 {
                let span = t_hi - t_lo;
                if !(span.is_finite() && span > 0.0) {
                    return 0.0;
                }
                let t_mid = 0.5 * (t_lo + t_hi);
                let f_max = [
                    frequency,
                    signal.frequency(t_lo),
                    signal.frequency(t_mid),
                    signal.frequency(t_hi),
                ]
                .into_iter()
                .filter(|f| f.is_finite() && *f > 0.0)
                .fold(0.0_f64, f64::max);
                let est_samples = if f_max > 0.0 {
                    (f_max * span * 16.0).ceil() as usize
                } else {
                    256
                };
                let samples = est_samples.clamp(256, 4096);
                let dt = span / samples as f64;
                (0..=samples)
                    .map(|i| signal.amplitude(t_lo + i as f64 * dt).abs())
                    .fold(0.0_f64, f64::max)
            };

            let peak = if time_sample.is_finite() && time_sample != 0.0 {
                let t_lo = (time_sample - window_s).max(0.0);
                let t_hi = time_sample + window_s;
                let around_sample = sample_peak(t_lo, t_hi);
                if t_lo > 0.0 {
                    around_sample.max(sample_peak(0.0, window_s))
                } else {
                    around_sample
                }
            } else {
                sample_peak(0.0, window_s)
            };
            peak.max(signal.amplitude(time_sample).abs())
        } else {
            signal.amplitude(time_sample).abs()
        };

        let focal_properties = Self::extract_focal_properties(source);

        Ok(Self {
            position,
            source_class,
            frequency,
            amplitude,
            phase,
            focal_properties,
        })
    }

    /// Classify domain source for PINN physics.
    fn classify_source(source: &dyn Source, position_count: usize) -> PinnSourceClass {
        match source.source_type() {
            SourceField::Pressure => {
                if position_count == 1 {
                    PinnSourceClass::Monopole
                } else {
                    PinnSourceClass::Distributed
                }
            }
            SourceField::VelocityX | SourceField::VelocityY | SourceField::VelocityZ => {
                PinnSourceClass::Dipole
            }
        }
    }

    /// Extract focal properties from domain source via `Source::get_focal_properties`.
    fn extract_focal_properties(source: &dyn Source) -> Option<PinnSourceFocalProperties> {
        source.get_focal_properties().map(|props| props.into())
    }

    /// Source term coefficient S(t) = amplitude · cos(ωt + φ).
    pub fn source_term_coefficient(&self, t: f64) -> f64 {
        let omega = TWO_PI * self.frequency;
        self.amplitude * (omega * t + self.phase).cos()
    }

    /// Check if point (x, y, z) is within `tolerance` of the source position.
    pub fn is_near_position(&self, x: f64, y: f64, z: f64, tolerance: f64) -> bool {
        let dx = x - self.position.0;
        let dy = y - self.position.1;
        let dz = z - self.position.2;
        let dist_sq = dx * dx + dy * dy + dz * dz;
        dist_sq <= tolerance * tolerance
    }
}

/// Adapter errors.
#[derive(Debug, thiserror::Error)]
pub enum AdapterError {
    #[error("Source has no positions defined")]
    NoSourcePositions,

    #[error("Incompatible source type for PINN physics: {0}")]
    IncompatibleSourceType(String),

    #[error("Missing required source metadata: {0}")]
    MissingMetadata(String),
}

/// Convert multiple domain sources to PINN source specifications.
/// # Errors
/// - Propagates [`AdapterError`] from [`PinnAcousticSource::from_domain_source`].
///
pub fn adapt_sources(
    sources: &[Arc<dyn Source>],
    time_sample: f64,
) -> Result<Vec<PinnAcousticSource>, AdapterError> {
    sources
        .iter()
        .map(|s| PinnAcousticSource::from_domain_source(s.as_ref(), time_sample))
        .collect()
}
