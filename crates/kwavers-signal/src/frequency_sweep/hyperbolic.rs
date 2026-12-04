// frequency_sweep/hyperbolic.rs - Hyperbolic frequency sweep

use super::{
    constants::{EPSILON, MIN_FREQUENCY, MIN_SWEEP_DURATION, TWO_PI},
    FrequencySweep,
};
use crate::Signal;

/// Hyperbolic frequency sweep
///
/// Frequency varies hyperbolically with time
#[derive(Debug, Clone)]
pub struct HyperbolicSweep {
    start_frequency: f64,
    stop_frequency: f64,
    duration: f64,
    amplitude: f64,
}

impl HyperbolicSweep {
    /// Create new hyperbolic sweep - USING all parameters
    /// # Panics
    /// - Panics if assertion fails: `Start frequency too low`.
    /// - Panics if assertion fails: `Stop frequency too low`.
    /// - Panics if assertion fails: `Duration too short`.
    /// - Panics if assertion fails: `Amplitude must be non-negative`.
    ///
    #[must_use]
    pub fn new(start_freq: f64, stop_freq: f64, duration: f64, amplitude: f64) -> Self {
        assert!(start_freq > MIN_FREQUENCY, "Start frequency too low");
        assert!(stop_freq > MIN_FREQUENCY, "Stop frequency too low");
        assert!(duration > MIN_SWEEP_DURATION, "Duration too short");
        assert!(amplitude >= 0.0, "Amplitude must be non-negative");

        Self {
            start_frequency: start_freq,
            stop_frequency: stop_freq,
            duration,
            amplitude,
        }
    }
}

impl Signal for HyperbolicSweep {
    fn amplitude(&self, t: f64) -> f64 {
        if t < 0.0 || t > self.duration {
            return 0.0;
        }

        let phase = FrequencySweep::phase(self, t);
        self.amplitude * phase.sin()
    }

    fn duration(&self) -> Option<f64> {
        Some(self.duration)
    }

    fn frequency(&self, t: f64) -> f64 {
        self.instantaneous_frequency(t)
    }

    fn phase(&self, t: f64) -> f64 {
        FrequencySweep::phase(self, t)
    }

    crate::signal_clone_box!(Signal);
}

impl FrequencySweep for HyperbolicSweep {
    fn instantaneous_frequency(&self, t: f64) -> f64 {
        if t < 0.0 || t > self.duration {
            return 0.0;
        }

        // Linear-period (hyperbolic) sweep from f0 to f1:
        // f(t) = f0*f1*T / (f1*T - (f1-f0)*t), so f(0) = f0 and f(T) = f1.
        let f0 = self.start_frequency;
        let f1 = self.stop_frequency;
        if (f1 - f0).abs() < EPSILON {
            return f0;
        }
        let denominator = f1 * self.duration - (f1 - f0) * t;

        if denominator.abs() < EPSILON {
            f1
        } else {
            f0 * f1 * self.duration / denominator
        }
    }

    fn phase(&self, t: f64) -> f64 {
        if t < 0.0 || t > self.duration {
            return 0.0;
        }

        // Phase is the integral of 2*pi*f(t):
        // phi(t) = -2*pi*f0*f1*T/(f1-f0) * ln(1 - (f1-f0)*t/(f1*T))
        let f0 = self.start_frequency;
        let f1 = self.stop_frequency;
        if (f1 - f0).abs() < EPSILON {
            return TWO_PI * f0 * t;
        }
        let argument = 1.0 - (f1 - f0) * t / (f1 * self.duration);

        if argument.abs() < EPSILON {
            TWO_PI * f1 * t
        } else {
            -TWO_PI * f0 * f1 * self.duration / (f1 - f0) * argument.ln()
        }
    }

    fn sweep_rate(&self, t: f64) -> f64 {
        if t < 0.0 || t > self.duration {
            return 0.0;
        }

        let f0 = self.start_frequency;
        let f1 = self.stop_frequency;
        if (f1 - f0).abs() < EPSILON {
            return 0.0;
        }
        let freq = self.instantaneous_frequency(t);
        freq * freq * (f1 - f0) / (f0 * f1 * self.duration)
    }

    fn start_frequency(&self) -> f64 {
        self.start_frequency
    }

    fn stop_frequency(&self) -> f64 {
        self.stop_frequency
    }

    fn sweep_duration(&self) -> f64 {
        self.duration
    }
}
