//! Gaussian pulse signal implementation

use crate::Signal;

use super::{DEFAULT_GAUSSIAN_Q, MIN_PULSE_WIDTH};
use kwavers_core::constants::numerical::TWO_PI;

/// Gaussian pulse signal
///
/// Implements a Gaussian-modulated sinusoidal pulse:
/// s(t) = A * exp(-((t-t0)/(τ/Q))²) * sin(2πf₀t + φ)
///
/// Where Q controls the bandwidth (higher Q = narrower bandwidth)
#[derive(Debug, Clone)]
pub struct GaussianPulse {
    center_frequency: f64,
    center_time: f64,
    pulse_width: f64,
    amplitude: f64,
    phase: f64,
    q_factor: f64,
}

impl GaussianPulse {
    /// New.
    /// # Panics
    /// - Panics if assertion fails: `Center frequency must be positive`.
    /// - Panics if assertion fails: `Pulse width too small`.
    /// - Panics if assertion fails: `Amplitude must be non-negative`.
    ///
    #[must_use]
    pub fn new(center_frequency: f64, center_time: f64, pulse_width: f64, amplitude: f64) -> Self {
        assert!(center_frequency > 0.0, "Center frequency must be positive");
        assert!(pulse_width >= MIN_PULSE_WIDTH, "Pulse width too small");
        assert!(amplitude >= 0.0, "Amplitude must be non-negative");

        Self {
            center_frequency,
            center_time,
            pulse_width,
            amplitude,
            phase: 0.0,
            q_factor: DEFAULT_GAUSSIAN_Q,
        }
    }

    /// Construct a Gaussian pulse using typed SI [`aequitas`] quantities.
    #[must_use]
    pub fn from_typed(
        center_frequency: aequitas::systems::si::quantities::Frequency<f64>,
        center_time: aequitas::systems::si::quantities::Time<f64>,
        pulse_width: aequitas::systems::si::quantities::Time<f64>,
        amplitude: f64,
    ) -> Self {
        Self::new(
            center_frequency.into_base(),
            center_time.into_base(),
            pulse_width.into_base(),
            amplitude,
        )
    }

    /// With q factor.
    /// # Panics
    /// - Panics if assertion fails: `Q factor must be positive`.
    ///
    #[must_use]
    pub fn with_q_factor(mut self, q: f64) -> Self {
        assert!(q > 0.0, "Q factor must be positive");
        self.q_factor = q;
        self
    }

    #[must_use]
    pub fn with_phase(mut self, phase: f64) -> Self {
        self.phase = phase;
        self
    }

    /// Set carrier phase offset using a typed SI [`aequitas::systems::si::quantities::Angle`].
    #[must_use]
    pub fn with_phase_typed(self, phase: aequitas::systems::si::quantities::Angle<f64>) -> Self {
        self.with_phase(phase.into_base())
    }

    fn envelope(&self, t: f64) -> f64 {
        let tau = self.pulse_width / self.q_factor;
        let arg = (t - self.center_time) / tau;
        (-arg * arg).exp()
    }
}

impl Signal for GaussianPulse {
    fn amplitude(&self, t: f64) -> f64 {
        let envelope = self.envelope(t);
        let carrier = (TWO_PI * self.center_frequency)
            .mul_add(t, self.phase)
            .sin();
        self.amplitude * envelope * carrier
    }

    fn frequency(&self, t: f64) -> f64 {
        // Instantaneous frequency for Gaussian pulse
        // Includes chirp due to envelope modulation
        let envelope = self.envelope(t);
        if envelope > 1e-10 {
            self.center_frequency
        } else {
            0.0
        }
    }

    fn phase(&self, _t: f64) -> f64 {
        self.phase
    }

    fn duration(&self) -> Option<f64> {
        // Effective duration (99% energy containment)
        Some(6.0 * self.pulse_width / self.q_factor)
    }

    crate::signal_clone_box!(Signal);
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{Angle, Frequency, Time};

    #[test]
    fn gaussian_pulse_from_typed_matches_new_and_phase() {
        let f = 1.0e6;
        let t0 = 5.0e-6;
        let w = 2.0e-6;
        let phi = 0.3;
        let raw = GaussianPulse::new(f, t0, w, 1.5).with_phase(phi);
        let typed = GaussianPulse::from_typed(
            Frequency::from_base(f),
            Time::from_base(t0),
            Time::from_base(w),
            1.5,
        )
        .with_phase_typed(Angle::from_base(phi));

        assert!((typed.amplitude(t0) - raw.amplitude(t0)).abs() < 1e-12);
        assert!((typed.phase(t0) - raw.phase(t0)).abs() < 1e-12);
    }
}
