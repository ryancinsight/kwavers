// frequency_sweep/hyperbolic.rs - Hyperbolic frequency sweep

use super::{
    constants::{MIN_FREQUENCY, MIN_SWEEP_DURATION, TWO_PI},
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

        // Interpolate the period from 1/f0 to 1/f1.
        let u = t / self.duration;
        let period = (1.0 - u) / self.start_frequency + u / self.stop_frequency;
        period.recip()
    }

    fn phase(&self, t: f64) -> f64 {
        if t < 0.0 || t > self.duration {
            return 0.0;
        }

        let f0 = self.start_frequency;
        let f1 = self.stop_frequency;
        let u = t / self.duration;
        let x = ((f0 - f1) / f1) * u;

        // The integral is f0 * t * ln(1+x)/x. Use the limit at zero
        // and interpolate the period ratio directly near x = -1.
        let correction = if x == 0.0 {
            1.0
        } else if x < -0.5 {
            let period_ratio = (1.0 - u) + u * (f0 / f1);
            period_ratio.ln() / x
        } else {
            x.ln_1p() / x
        };
        TWO_PI * (f0 * t) * correction
    }

    fn sweep_rate(&self, t: f64) -> f64 {
        if t < 0.0 || t > self.duration {
            return 0.0;
        }

        let freq = self.instantaneous_frequency(t);
        let f0 = self.start_frequency;
        let f1 = self.stop_frequency;
        freq * (freq / f0) * ((f1 - f0) / f1) / self.duration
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints_and_phase_agree_for_both_sweep_directions() {
        let duration = 100.0e-6;
        for (start, stop) in [(1.0e6, 2.0e6), (2.0e6, 1.0e6)] {
            let sweep = HyperbolicSweep::new(start, stop, duration, 1.0);
            assert!((sweep.instantaneous_frequency(0.0) / start - 1.0).abs() < 1.0e-12);
            assert!((sweep.instantaneous_frequency(duration) / stop - 1.0).abs() < 1.0e-12);
            let midpoint = duration / 2.0;
            let expected_period = 0.5 / start + 0.5 / stop;
            let frequency = sweep.instantaneous_frequency(midpoint);
            assert!((frequency * expected_period - 1.0).abs() < 1.0e-12);
            let h = 1.0e-9;
            let from_phase = (FrequencySweep::phase(&sweep, midpoint + h)
                - FrequencySweep::phase(&sweep, midpoint - h))
                / (2.0 * h * TWO_PI);
            assert!((from_phase / frequency - 1.0).abs() < 1.0e-9);
            assert_eq!(sweep.sweep_rate(midpoint).signum(), (stop - start).signum());
        }
    }

    #[test]
    fn phase_is_accurate_for_a_nearly_constant_frequency() {
        let start = 1.0e6;
        let duration = 100.0e-6;
        let t = duration / 2.0;
        for stop in [start, start + 1.0e-9, start - 1.0e-9] {
            let sweep = HyperbolicSweep::new(start, stop, duration, 1.0);
            let expected_phase = TWO_PI * start * t;
            assert!((FrequencySweep::phase(&sweep, t) - expected_phase).abs() < 1.0e-9);
        }
    }
}
