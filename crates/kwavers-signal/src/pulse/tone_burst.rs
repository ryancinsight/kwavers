//! Tone burst signal implementation

use crate::window::{window_value, SignalWindowType};
use crate::Signal;
use kwavers_core::error::{KwaversError, KwaversResult};

use super::MAX_TONE_BURST_CYCLES;
use kwavers_core::constants::numerical::TWO_PI;

/// Tone burst signal - windowed sinusoid with specific number of cycles
///
/// Common in ultrasound applications for controlled excitation
#[derive(Debug, Clone)]
pub struct ToneBurst {
    center_frequency: f64,
    num_cycles: f64,
    start_time: f64,
    amplitude: f64,
    phase: f64,
    window_type: SignalWindowType,
}

impl ToneBurst {
    /// New.
    /// # Panics
    /// - Panics if assertion fails: `Center frequency must be positive`.
    /// - Panics if assertion fails: `Amplitude must be non-negative`.
    ///
    #[must_use]
    pub fn new(center_frequency: f64, num_cycles: f64, start_time: f64, amplitude: f64) -> Self {
        assert!(center_frequency > 0.0, "Center frequency must be positive");
        assert!(num_cycles > 0.0 && num_cycles <= MAX_TONE_BURST_CYCLES as f64);
        assert!(amplitude >= 0.0, "Amplitude must be non-negative");

        Self {
            center_frequency,
            num_cycles,
            start_time,
            amplitude,
            phase: 0.0,
            window_type: SignalWindowType::Hann,
        }
    }
    /// Try new.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn try_new(
        center_frequency: f64,
        num_cycles: f64,
        start_time: f64,
        amplitude: f64,
    ) -> KwaversResult<Self> {
        if !center_frequency.is_finite() || center_frequency <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "center_frequency must be finite and > 0, got {center_frequency}"
            )));
        }
        if !num_cycles.is_finite() || num_cycles <= 0.0 || num_cycles > MAX_TONE_BURST_CYCLES as f64
        {
            return Err(KwaversError::InvalidInput(format!(
                "num_cycles must be finite, in (0, {}], got {num_cycles}",
                MAX_TONE_BURST_CYCLES
            )));
        }
        if !start_time.is_finite() {
            return Err(KwaversError::InvalidInput(format!(
                "start_time must be finite, got {start_time}"
            )));
        }
        if !amplitude.is_finite() || amplitude < 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "amplitude must be finite and >= 0, got {amplitude}"
            )));
        }

        Ok(Self {
            center_frequency,
            num_cycles,
            start_time,
            amplitude,
            phase: 0.0,
            window_type: SignalWindowType::Hann,
        })
    }

    /// Construct a tone burst using typed SI [`aequitas`] quantities so
    /// `num_cycles` (dimensionless) and `start_time` (seconds) cannot be swapped.
    #[must_use]
    pub fn from_typed(
        center_frequency: aequitas::systems::si::quantities::Frequency<f64>,
        num_cycles: f64,
        start_time: aequitas::systems::si::quantities::Time<f64>,
        amplitude: f64,
    ) -> Self {
        Self::new(
            center_frequency.into_base(),
            num_cycles,
            start_time.into_base(),
            amplitude,
        )
    }

    #[must_use]
    pub fn with_window(mut self, window_type: SignalWindowType) -> Self {
        self.window_type = window_type;
        self
    }

    /// With phase (radians).
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    #[must_use]
    pub fn with_phase(mut self, phase: f64) -> Self {
        assert!(phase.is_finite(), "Phase must be finite");
        self.phase = phase;
        self
    }

    /// Set carrier phase offset using a typed SI [`aequitas::systems::si::quantities::Angle`].
    #[must_use]
    pub fn with_phase_typed(self, phase: aequitas::systems::si::quantities::Angle<f64>) -> Self {
        self.with_phase(phase.into_base())
    }

    fn duration_seconds(&self) -> f64 {
        self.num_cycles / self.center_frequency
    }

    fn window(&self, t: f64) -> (f64, f64) {
        let relative_time = t - self.start_time;
        let duration = self.duration_seconds();

        if relative_time < 0.0 || relative_time > duration {
            return (0.0, relative_time);
        }

        let normalized_time = relative_time / duration;
        (
            window_value(self.window_type, normalized_time),
            relative_time,
        )
    }
}

impl Signal for ToneBurst {
    fn amplitude(&self, t: f64) -> f64 {
        let (window, relative_time) = self.window(t);
        let carrier = (TWO_PI * self.center_frequency)
            .mul_add(relative_time, self.phase)
            .sin();
        self.amplitude * window * carrier
    }

    fn frequency(&self, _t: f64) -> f64 {
        self.center_frequency
    }

    fn phase(&self, _t: f64) -> f64 {
        self.phase
    }

    fn duration(&self) -> Option<f64> {
        Some(self.duration_seconds())
    }

    crate::signal_clone_box!(Signal);
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{Angle, Frequency, Time};

    #[test]
    fn tone_burst_from_typed_matches_new_and_phase() {
        let f = 1.0e6;
        let t0 = 2.0e-6;
        let phi = 0.5;
        let raw = ToneBurst::new(f, 5.0, t0, 2.0).with_phase(phi);
        let typed =
            ToneBurst::from_typed(Frequency::from_base(f), 5.0, Time::from_base(t0), 2.0)
                .with_phase_typed(Angle::from_base(phi));

        let t = t0 + 2.5 / f;
        assert!((typed.amplitude(t) - raw.amplitude(t)).abs() < 1e-12);
        assert!((typed.frequency(t) - raw.frequency(t)).abs() < 1e-12);
        assert!((typed.phase(t) - raw.phase(t)).abs() < 1e-12);
    }
}
