//! Source wavelet implementations for seismic imaging.

use kwavers_core::constants::numerical::TWO_PI;
use std::f64::consts::PI;

/// Gaussian wavelet generator
#[derive(Debug)]
pub struct GaussianWavelet {
    /// Standard deviation in time domain
    pub sigma: f64,
    /// Time shift for causality
    pub time_shift: f64,
}

impl GaussianWavelet {
    /// Create a new Gaussian wavelet
    #[must_use]
    pub fn new(sigma: f64) -> Self {
        Self {
            sigma,
            time_shift: 3.0 * sigma, // 3 sigma for causality
        }
    }

    /// Evaluate the Gaussian wavelet at time t
    #[must_use]
    pub fn evaluate(&self, t: f64) -> f64 {
        let t_shifted = t - self.time_shift;
        let arg = -0.5 * (t_shifted / self.sigma).powi(2);
        arg.exp() / (self.sigma * (TWO_PI).sqrt())
    }

    /// Generate a time series of the wavelet
    #[must_use]
    pub fn generate_time_series(&self, dt: f64, n_samples: usize) -> Vec<f64> {
        (0..n_samples)
            .map(|i| self.evaluate(i as f64 * dt))
            .collect()
    }
}

/// Ormsby wavelet (trapezoidal bandpass filter)
#[derive(Debug)]
pub struct OrmsbyWavelet {
    /// Low cut frequency
    pub f1: f64,
    /// Low pass frequency
    pub f2: f64,
    /// High pass frequency
    pub f3: f64,
    /// High cut frequency
    pub f4: f64,
}

impl OrmsbyWavelet {
    /// Create a new Ormsby wavelet with specified frequency band
    /// # Panics
    /// - Panics if assertion fails: `Frequencies must be in ascending order`.
    ///
    #[must_use]
    pub fn new(f1: f64, f2: f64, f3: f64, f4: f64) -> Self {
        assert!(
            f1 < f2 && f2 < f3 && f3 < f4,
            "Frequencies must be in ascending order"
        );
        Self { f1, f2, f3, f4 }
    }

    /// Evaluate the zero-phase Ormsby wavelet at time t.
    #[must_use]
    pub fn evaluate(&self, t: f64) -> f64 {
        let pi_t = PI * t;
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
        let taper = |low: f64, high: f64| {
            // Factor the difference of the squared sine terms. This also
            // evaluates their limit at t = 0 and avoids dividing by a narrow band.
            let sum = high + low;
            sum * sinc(pi_t * sum) * sinc(pi_t * (high - low))
        };

        PI * (taper(self.f3, self.f4) - taper(self.f1, self.f2))
    }

    /// Generate a time series of the wavelet
    #[must_use]
    pub fn generate_time_series(&self, dt: f64, n_samples: usize) -> Vec<f64> {
        (0..n_samples)
            .map(|i| {
                let t = (i as f64 - n_samples as f64 / 2.0) * dt;
                self.evaluate(t)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ormsby_center_sample_matches_the_zero_time_limit() {
        let wavelet = OrmsbyWavelet::new(5.0, 10.0, 40.0, 60.0);
        let peak = PI * 85.0;
        let series = wavelet.generate_time_series(1e-3, 2048);
        assert_eq!(series[1024], peak);
        assert!((wavelet.evaluate(1e-12) - peak).abs() < 1e-10);
        assert_eq!(wavelet.evaluate(0.003), wavelet.evaluate(-0.003));
    }

    #[test]
    fn ormsby_spectrum_has_both_tapers_and_the_flat_passband() {
        const DT: f64 = 1e-3;
        let wavelet = OrmsbyWavelet::new(5.0, 10.0, 40.0, 60.0);
        let series = wavelet.generate_time_series(DT, 2048);
        let amplitude = |frequency: f64| {
            let (real, imag) =
                series
                    .iter()
                    .zip(0_u32..)
                    .fold((0.0, 0.0), |(real, imag), (&sample, index)| {
                        let phase = TWO_PI * frequency * DT * (f64::from(index) - 1024.0);
                        let (sin, cos) = phase.sin_cos();
                        (real + sample * cos, imag + sample * sin)
                    });
            real.hypot(imag)
        };

        let passband = amplitude(25.0);
        for (frequency, expected) in [
            (2.0, 0.0),
            (5.0, 0.0),
            (7.0, 0.4),
            (10.0, 1.0),
            (40.0, 1.0),
            (50.0, 0.5),
            (60.0, 0.0),
            (70.0, 0.0),
        ] {
            let normalized = amplitude(frequency) / passband;
            assert!(
                (normalized - expected).abs() < 0.02,
                "normalized amplitude at {frequency} Hz was {normalized}, expected {expected}"
            );
        }
    }
}
