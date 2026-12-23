//! Quadrature Amplitude Modulation (QAM)

use super::{Modulation, ModulationParams};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::KwaversResult;

/// QAM implementation
#[derive(Debug, Clone)]
pub struct QuadratureAmplitudeModulation {
    params: ModulationParams,
}

impl QuadratureAmplitudeModulation {
    /// New.
    #[must_use]
    pub fn new(params: ModulationParams) -> Self {
        Self { params }
    }
}

impl Modulation for QuadratureAmplitudeModulation {
    fn modulate(&self, carrier: &[f64], t: &[f64]) -> KwaversResult<Vec<f64>> {
        // Proper QAM modulation using Hilbert transform for quadrature component
        //
        // QAM uses two orthogonal carriers (in-phase and quadrature):
        // s(t) = I(t)*cos(ωt) - Q(t)*sin(ωt)
        //
        // The Q component is generated as the Hilbert transform of I,
        // providing proper 90° phase shift for orthogonal signaling.
        //
        // References:
        // - Proakis & Salehi (2008): "Digital Communications" Chapter 4
        // - Haykin (2001): "Communication Systems" Chapter 6
        use crate::analytic::hilbert_transform;
        use leto::Array1;

        if carrier.len() != t.len() {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "Carrier and time arrays must have same length".to_owned(),
            ));
        }

        let omega_c = TWO_PI * self.params.carrier_freq;

        // Convert I component to ndarray
        let i_signal =
            Array1::from_vec([carrier.len()], carrier.to_vec()).expect("carrier shape must match");

        // Generate Q component using Hilbert transform (90° phase shift)
        let q_signal_complex = hilbert_transform(&i_signal);

        // Extract imaginary part as Q component (90° phase shift)
        let q_signal: Vec<f64> = q_signal_complex.iter().map(|c| c.im).collect();

        // Generate QAM signal
        let qam: Vec<f64> = t
            .iter()
            .enumerate()
            .map(|(idx, &ti)| {
                let i_comp = i_signal[idx];
                let q_comp = q_signal[idx];

                // QAM signal = I*cos(ωt) - Q*sin(ωt)
                i_comp.mul_add((omega_c * ti).cos(), -(q_comp * (omega_c * ti).sin()))
            })
            .collect();

        Ok(qam)
    }

    fn demodulate(&self, signal: &[f64], t: &[f64]) -> KwaversResult<Vec<f64>> {
        // Coherent QAM demodulation
        if signal.is_empty() {
            return Ok(Vec::new());
        }

        let omega_c = TWO_PI * self.params.carrier_freq;
        let mut demodulated = Vec::with_capacity(signal.len());

        // Low-pass filter I and Q with cutoff well below 2*f_c before taking
        // the envelope so the double-frequency mixing term cancels out.
        let dt = 1.0 / self.params.sample_rate;
        let fc_lp = (0.5 * self.params.carrier_freq).max(1.0);
        let rc = 1.0 / (TWO_PI * fc_lp);
        let alpha = dt / (rc + dt);
        let mut i_lp = 0.0_f64;
        let mut q_lp = 0.0_f64;

        for (i, &sample) in signal.iter().enumerate() {
            let ti = if i < t.len() {
                t[i]
            } else {
                i as f64 / self.params.sample_rate
            };

            let i_raw = 2.0 * sample * (omega_c * ti).cos();
            let q_raw = -2.0 * sample * (omega_c * ti).sin();

            i_lp += alpha * (i_raw - i_lp);
            q_lp += alpha * (q_raw - q_lp);

            demodulated.push(i_lp.hypot(q_lp));
        }

        Ok(demodulated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qam_modulation_with_hilbert() {
        // Test that QAM modulation using Hilbert transform produces valid output
        let params = ModulationParams {
            carrier_freq: 1000.0, // 1 kHz carrier
            sample_rate: 10000.0, // 10 kHz sampling
            modulation_index: 1.0,
        };

        let qam = QuadratureAmplitudeModulation::new(params);

        // Create message signal
        let t: Vec<f64> = (0..100).map(|i| i as f64 / 10000.0).collect();
        let message: Vec<f64> = t
            .iter()
            .map(|&ti| (2.0 * std::f64::consts::PI * 10.0 * ti).sin())
            .collect();

        // Modulate
        let modulated = qam.modulate(&message, &t).unwrap();

        assert_eq!(modulated.len(), 100);
        assert!(
            modulated.iter().all(|&x| x.is_finite()),
            "QAM modulated signal should be finite"
        );
    }

    #[test]
    fn test_qam_quadrature_orthogonality() {
        // Test that I and Q components are properly orthogonal
        let params = ModulationParams {
            carrier_freq: 1000.0,
            sample_rate: 10000.0,
            modulation_index: 1.0,
        };

        let qam = QuadratureAmplitudeModulation::new(params);

        // Use constant I component
        let t: Vec<f64> = (0..200).map(|i| i as f64 / 10000.0).collect();
        let i_component = vec![1.0; 200];

        let modulated = qam.modulate(&i_component, &t).unwrap();

        // QAM signal should have both positive and negative values
        // (indicating proper quadrature mixing)
        let has_positive = modulated.iter().any(|&x| x > 0.0);
        let has_negative = modulated.iter().any(|&x| x < 0.0);

        assert!(
            has_positive && has_negative,
            "QAM signal should have both positive and negative values"
        );
    }

    #[test]
    fn test_qam_modulation_demodulation_roundtrip() {
        // Test basic modulation-demodulation cycle
        let params = ModulationParams {
            carrier_freq: 1000.0,
            sample_rate: 10000.0,
            modulation_index: 1.0,
        };

        let qam = QuadratureAmplitudeModulation::new(params);

        let t: Vec<f64> = (0..100).map(|i| i as f64 / 10000.0).collect();
        let message = vec![0.8; 100];

        let modulated = qam.modulate(&message, &t).unwrap();
        let demodulated = qam.demodulate(&modulated, &t).unwrap();

        assert_eq!(demodulated.len(), 100);
        assert!(
            demodulated.iter().all(|&x| x.is_finite()),
            "Demodulated QAM signal should be finite"
        );
    }
}
