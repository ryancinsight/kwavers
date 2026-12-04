//! TDOAProcessor implementation.

use super::super::multilateration::{Multilateration, MultilaterationConfig};
use super::types::TDOAConfig;
use crate::signal_processing::localization::{LocalizationProcessor, SourceLocation};
use kwavers_core::error::{KwaversError, KwaversResult};

/// Estimate a 3D position from one arrival time or relative delay per receiver.
///
/// Differences are formed relative to the first receiver. A common offset in the
/// supplied times therefore has no effect on the result.
#[derive(Debug)]
pub struct TDOAProcessor {
    pub(super) config: TDOAConfig,
}

impl TDOAProcessor {
    /// Create new TDOA processor
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new(config: &TDOAConfig) -> KwaversResult<Self> {
        config.config.validate()?;

        if config.refinement_iterations == 0 {
            return Err(KwaversError::InvalidInput(
                "Refinement iterations must be > 0".to_owned(),
            ));
        }

        if !config.convergence_tolerance.is_finite() || config.convergence_tolerance <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "Convergence tolerance must be finite and > 0".to_owned(),
            ));
        }

        Ok(Self {
            config: config.clone(),
        })
    }
}

impl LocalizationProcessor for TDOAProcessor {
    fn localize(
        &self,
        time_delays: &[f64],
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<SourceLocation> {
        if sensor_positions.len() < 4 {
            return Err(KwaversError::InvalidInput(
                "Need at least 4 sensors for 3D TDOA localization".to_owned(),
            ));
        }
        if time_delays.len() != sensor_positions.len() {
            return Err(KwaversError::InvalidInput(
                "Need one arrival time or relative delay per sensor".to_owned(),
            ));
        }
        if !time_delays.iter().all(|time| time.is_finite())
            || !sensor_positions
                .iter()
                .flatten()
                .all(|coord| coord.is_finite())
        {
            return Err(KwaversError::InvalidInput(
                "Sensor positions and delays must be finite".to_owned(),
            ));
        }

        let c = self.config.config.sound_speed;
        let solution = Multilateration::new(
            sensor_positions.to_vec(),
            MultilaterationConfig {
                sound_speed: c,
                max_iterations: self.config.refinement_iterations,
                convergence_tolerance: c * self.config.convergence_tolerance,
                ..MultilaterationConfig::default()
            },
        )?
        .localize(time_delays)?;

        // The reference row contributes no independent range difference.
        let rms_distance = solution.residual / ((sensor_positions.len() - 1) as f64).sqrt();
        let sample_distance = c / self.config.config.sampling_frequency;
        Ok(SourceLocation {
            position: solution.position,
            confidence: (-rms_distance / sample_distance).exp(),
            uncertainty: rms_distance,
        })
    }

    fn name(&self) -> &'static str {
        "TDOA"
    }
}
