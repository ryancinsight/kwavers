//! Frequency Modulation (FM)

use super::{Modulation, ModulationParams};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::KwaversResult;

/// Frequency modulation implementation
#[derive(Debug, Clone)]
pub struct FrequencyModulation {
    params: ModulationParams,
}

impl FrequencyModulation {
    /// New.
    #[must_use]
    pub fn new(params: ModulationParams) -> Self {
        Self { params }
    }
}

impl Modulation for FrequencyModulation {
    fn modulate(&self, carrier: &[f64], t: &[f64]) -> KwaversResult<Vec<f64>> {
        // FM modulation: y(t) = A*cos(2π*fc*t + β*∫m(τ)dτ)
        let omega_c = TWO_PI * self.params.carrier_freq;
        let beta = self.params.modulation_index;

        let default_dt = 1.0 / self.params.sample_rate;
        let mut phase = 0.0;
        let mut prev_t: Option<f64> = None;

        Ok(t.iter()
            .zip(carrier.iter())
            .map(|(&ti, &msg)| {
                let step = match prev_t {
                    Some(prev) => ti - prev,
                    None => default_dt,
                };
                prev_t = Some(ti);
                let step = if step > 0.0 { step } else { default_dt };
                phase += msg * step;
                (omega_c * ti + beta * phase).cos()
            })
            .collect())
    }

    fn demodulate(&self, signal: &[f64], t: &[f64]) -> KwaversResult<Vec<f64>> {
        // FM demodulation using proper Hilbert transform and instantaneous frequency
        //
        // This implements the proper demodulation using the analytic signal approach:
        // 1. Compute analytic signal z(t) = s(t) + j*H[s(t)]
        // 2. Extract instantaneous phase: φ(t) = atan2(H[s(t)], s(t))
        // 3. Compute instantaneous frequency: f(t) = (1/2π) dφ/dt
        //
        // References:
        // - Boashash (1992): "Estimating and interpreting the instantaneous frequency"
        // - Marple (1999): "Computing the discrete-time analytic signal via FFT"
        use crate::analytic::instantaneous_frequency;
        use leto::Array1;

        if signal.len() < 2 {
            return Ok(signal.to_vec());
        }

        // Convert to ndarray for signal processing
        let signal_array =
            Array1::from_vec([signal.len()], signal.to_vec()).expect("signal shape must match");

        // Compute sample rate from time array
        let dt = if t.len() > 1 {
            t[1] - t[0]
        } else {
            1.0 / self.params.sample_rate
        };

        // Compute instantaneous frequency using Hilbert transform
        let inst_freq = instantaneous_frequency(&signal_array, dt);

        // Remove carrier frequency to get baseband signal.
        // modulate() applies beta as an angular deviation (rad/s per unit m),
        // so f_inst = f_c + beta*m/(2*pi) and m = (f - f_c)*2*pi/beta.
        let carrier_freq = self.params.carrier_freq;
        let demodulated: Vec<f64> = inst_freq
            .iter()
            .map(|&f| (f - carrier_freq) * TWO_PI / self.params.modulation_index)
            .collect();

        Ok(demodulated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fm_modulation_demodulation() {
        // Test that FM modulation followed by demodulation recovers the signal
        let params = ModulationParams {
            carrier_freq: 1000.0,  // 1 kHz carrier
            sample_rate: 10000.0,  // 10 kHz sampling
            modulation_index: 5.0, // FM modulation index
        };

        let fm = FrequencyModulation::new(params);

        // Create simple message signal (low frequency sine wave)
        let t: Vec<f64> = (0..200).map(|i| i as f64 / 10000.0).collect();
        let message: Vec<f64> = t
            .iter()
            .map(|&ti| (2.0 * std::f64::consts::PI * 10.0 * ti).sin())
            .collect();

        // Modulate
        let modulated = fm.modulate(&message, &t).unwrap();
        assert_eq!(modulated.len(), 200);

        // Demodulate
        let demodulated = fm.demodulate(&modulated, &t).unwrap();
        assert_eq!(demodulated.len(), 200);

        // Check that demodulated signal is finite
        assert!(
            demodulated.iter().all(|&x| x.is_finite()),
            "Demodulated signal should be finite"
        );
    }

    #[test]
    fn test_fm_hilbert_based_demodulation_produces_finite_values() {
        // Test that Hilbert-based demodulation produces finite values
        let params = ModulationParams {
            carrier_freq: 1000.0,
            sample_rate: 10000.0,
            modulation_index: 2.0,
        };

        let fm = FrequencyModulation::new(params);

        // Create simple message signal
        let t: Vec<f64> = (0..100).map(|i| i as f64 / 10000.0).collect();
        let message: Vec<f64> = t
            .iter()
            .map(|&ti| 0.3 * (2.0 * std::f64::consts::PI * 5.0 * ti).sin())
            .collect();

        let modulated = fm.modulate(&message, &t).unwrap();
        let demodulated = fm.demodulate(&modulated, &t).unwrap();

        // Demodulated signal should be finite
        assert!(
            demodulated.iter().all(|&x| x.is_finite()),
            "Demodulated FM signal should be finite"
        );

        // Should have reasonable magnitude (not all zeros)
        let max_abs = demodulated.iter().map(|&x| x.abs()).fold(0.0f64, f64::max);

        assert!(
            max_abs > 1e-10,
            "Demodulated signal should have non-zero content: max = {}",
            max_abs
        );
    }
// Regression tests for kwavers issue #1273 (fixed by PR #1323).
//
// Placement: append inside `#[cfg(test)] mod tests` in
// crates/kwavers-signal/src/modulation/frequency.rs
// (the module already has `use super::*;`, which brings in
// FrequencyModulation, Modulation, ModulationParams and TWO_PI).
//
// Defect recap: modulate applied beta as an angular deviation
// (f_inst = f_c + beta*m/(2*pi)) while demodulate returned (f - f_c)/beta,
// so a round trip returned m/(2*pi). Secondary claim: modulate integrated
// the message with a fixed dt = 1/sample_rate and ignored the supplied
// t array's spacing.

    #[test]
    fn test_fm_round_trip_constant_message_regression_1273() {
        // Issue #1273's reproduction parameters: f_c = 1 MHz, fs = 10 MHz,
        // beta = 2*pi*5e4, constant message m = 1.
        // Pre-fix round trip returned 1/(2*pi) = 0.159155.
        let params = ModulationParams {
            carrier_freq: 1_000_000.0,
            sample_rate: 10_000_000.0,
            modulation_index: TWO_PI * 50_000.0,
        };
        let fm = FrequencyModulation::new(params);

        let n = 2000;
        let t: Vec<f64> = (0..n).map(|i| (i as f64) / 10_000_000.0).collect();
        let message = vec![1.0_f64; n];

        let modulated = fm.modulate(&message, &t).unwrap();
        let demodulated = fm.demodulate(&modulated, &t).unwrap();

        assert_eq!(demodulated.len(), n);
        // Interior only: keep clear of any Hilbert edge behaviour.
        for (i, &m) in demodulated.iter().enumerate().take(n - 10).skip(10) {
            assert!(
                (m - 1.0).abs() < 0.01,
                "sample {i}: expected ~1.0, got {m}"
            );
        }
    }

    #[test]
    fn test_fm_round_trip_supplied_time_spacing_regression_1273() {
        // Secondary claim of #1273: the supplied t array has spacing 2e-7 s
        // while 1/sample_rate = 1e-7 s. If modulate integrates with the fixed
        // 1/sample_rate step instead of the t spacing, the recovered message
        // is wrong (pre-fix round trip here returned 1/(4*pi) = 0.079577,
        // compounding the beta error with the half-rate phase integral).
        let params = ModulationParams {
            carrier_freq: 1_000_000.0,
            sample_rate: 10_000_000.0,
            modulation_index: TWO_PI * 50_000.0,
        };
        let fm = FrequencyModulation::new(params);

        let n = 2000;
        let t: Vec<f64> = (0..n).map(|i| (i as f64) * 2.0e-7).collect();
        let message = vec![1.0_f64; n];

        let modulated = fm.modulate(&message, &t).unwrap();
        let demodulated = fm.demodulate(&modulated, &t).unwrap();

        assert_eq!(demodulated.len(), n);
        for (i, &m) in demodulated.iter().enumerate().take(n - 10).skip(10) {
            assert!(
                (m - 1.0).abs() < 0.01,
                "sample {i}: expected ~1.0, got {m}"
            );
        }
    }
}
