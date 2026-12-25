//! Rectangular pulse signal implementation

use crate::Signal;
use std::f64::consts::PI;

use super::{DEFAULT_RISE_TIME_FRACTION, MIN_PULSE_WIDTH};
use kwavers_core::constants::numerical::TWO_PI;

/// Rectangular pulse with configurable rise/fall times
///
/// Implements a rectangular pulse with smooth transitions:
/// - Rise time: transition from 0 to full amplitude
/// - Fall time: transition from full amplitude to 0
#[derive(Debug, Clone)]
pub struct RectangularPulse {
    center_frequency: f64,
    start_time: f64,
    pulse_width: f64,
    amplitude: f64,
    phase: f64,
    rise_time: f64,
    fall_time: f64,
}

impl RectangularPulse {
    /// New.
    /// # Panics
    /// - Panics if assertion fails: `Center frequency must be positive`.
    /// - Panics if assertion fails: `Pulse width too small`.
    /// - Panics if assertion fails: `Amplitude must be non-negative`.
    ///
    #[must_use]
    pub fn new(center_frequency: f64, start_time: f64, pulse_width: f64, amplitude: f64) -> Self {
        assert!(center_frequency > 0.0, "Center frequency must be positive");
        assert!(pulse_width >= MIN_PULSE_WIDTH, "Pulse width too small");
        assert!(amplitude >= 0.0, "Amplitude must be non-negative");

        let transition_time = pulse_width * DEFAULT_RISE_TIME_FRACTION;

        Self {
            center_frequency,
            start_time,
            pulse_width,
            amplitude,
            phase: 0.0,
            rise_time: transition_time,
            fall_time: transition_time,
        }
    }

    /// Construct a rectangular pulse using typed SI [`aequitas`] quantities.
    #[must_use]
    pub fn from_typed(
        center_frequency: aequitas::systems::si::quantities::Frequency<f64>,
        start_time: aequitas::systems::si::quantities::Time<f64>,
        pulse_width: aequitas::systems::si::quantities::Time<f64>,
        amplitude: f64,
    ) -> Self {
        Self::new(
            center_frequency.into_base(),
            start_time.into_base(),
            pulse_width.into_base(),
            amplitude,
        )
    }

    /// With rise fall times.
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    #[must_use]
    pub fn with_rise_fall_times(mut self, rise_time: f64, fall_time: f64) -> Self {
        assert!(rise_time >= 0.0 && rise_time < self.pulse_width / 2.0);
        assert!(fall_time >= 0.0 && fall_time < self.pulse_width / 2.0);
        self.rise_time = rise_time;
        self.fall_time = fall_time;
        self
    }

    fn envelope(&self, t: f64) -> f64 {
        let relative_time = t - self.start_time;

        if relative_time < 0.0 {
            0.0
        } else if relative_time < self.rise_time {
            // Smooth rise using raised cosine
            0.5 * (1.0 - (PI * relative_time / self.rise_time).cos())
        } else if relative_time < self.pulse_width - self.fall_time {
            1.0
        } else if relative_time < self.pulse_width {
            // Smooth fall using raised cosine
            let fall_phase = (relative_time - (self.pulse_width - self.fall_time)) / self.fall_time;
            0.5 * (1.0 + (PI * fall_phase).cos())
        } else {
            0.0
        }
    }
}

impl Signal for RectangularPulse {
    fn amplitude(&self, t: f64) -> f64 {
        let envelope = self.envelope(t);
        let carrier = (TWO_PI * self.center_frequency)
            .mul_add(t, self.phase)
            .sin();
        self.amplitude * envelope * carrier
    }

    fn frequency(&self, _t: f64) -> f64 {
        self.center_frequency
    }

    fn phase(&self, _t: f64) -> f64 {
        self.phase
    }

    fn duration(&self) -> Option<f64> {
        Some(self.pulse_width)
    }

    crate::signal_clone_box!(Signal);
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{Frequency, Time};

    #[test]
    fn rectangular_pulse_from_typed_matches_new() {
        let f = 1.0e6;
        let t0 = 1.0e-6;
        let w = 4.0e-6;
        let raw = RectangularPulse::new(f, t0, w, 2.0);
        let typed = RectangularPulse::from_typed(
            Frequency::from_base(f),
            Time::from_base(t0),
            Time::from_base(w),
            2.0,
        );

        let t = t0 + 0.5 * w;
        assert!((typed.amplitude(t) - raw.amplitude(t)).abs() < 1e-12);
        assert_eq!(typed.duration(), raw.duration());
    }
}
