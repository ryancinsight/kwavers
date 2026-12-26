//! Nonlinear Scattering for Contrast-Enhanced Ultrasound
//!
//! Implements harmonic generation, subharmonic emission, and nonlinear
//! acoustic scattering from microbubble contrast agents.

use super::microbubble::MicrobubblePopulation;
use kwavers_core::constants::cavitation::VISCOSITY_WATER;
use kwavers_core::constants::fundamental::{
    ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM,
};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::KwaversResult;

/// Nonlinear scattering model for microbubbles
#[derive(Debug)]
pub struct NonlinearScattering {
    /// Harmonic generation efficiency
    harmonic_efficiency: f64,
}

impl NonlinearScattering {
    /// Create new nonlinear scattering model
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new() -> KwaversResult<Self> {
        Ok(Self {
            harmonic_efficiency: 0.3,
        })
    }

    /// Compute nonlinear scattering response
    ///
    /// # Arguments
    ///
    /// * `population` - Microbubble population
    /// * `concentration` - Local bubble concentration
    /// * `acoustic_pressure` - Incident acoustic pressure (Pa)
    /// * `frequency` - Acoustic frequency (Hz)
    ///
    /// # Returns
    ///
    /// Nonlinear scattering coefficient
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn compute_scattering(
        &self,
        population: &MicrobubblePopulation,
        concentration: f64,
        acoustic_pressure: f64,
        frequency: f64,
    ) -> KwaversResult<f64> {
        if concentration <= 0.0 {
            return Ok(0.0);
        }

        let linear_scattering = population.effective_scattering(
            frequency,
            ATMOSPHERIC_PRESSURE,
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            VISCOSITY_WATER,
        )?;

        // Nonlinear enhancement based on acoustic pressure amplitude (handles signed instantaneous p).
        let pressure_factor = (acoustic_pressure.abs() / 100_000.0).min(1.0); // Normalize to 100 kPa

        // Resonance enhancement
        let resonance_freq = population
            .reference_bubble
            .resonance_frequency(ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL);
        let freq_ratio = frequency / resonance_freq;
        let resonance_factor = 1.0 / (freq_ratio - 1.0).mul_add(freq_ratio - 1.0, 1.0);

        // Total nonlinear scattering
        let nonlinear_scattering = linear_scattering
            * concentration
            * self.harmonic_efficiency.mul_add(pressure_factor, 1.0)
            * resonance_factor;

        Ok(nonlinear_scattering)
    }
}

/// Harmonic imaging for CEUS
#[derive(Debug)]
pub struct HarmonicImaging {
    /// Harmonic frequencies to extract
    harmonic_frequencies: Vec<f64>,
    /// Imaging parameters
    pub parameters: HarmonicImagingParameters,
}

#[derive(Debug, Clone)]
pub struct HarmonicImagingParameters {
    /// Transmit frequency (Hz)
    pub transmit_freq: f64,
    /// Receive bandwidth (Hz)
    pub bandwidth: f64,
    /// Mechanical index
    pub mechanical_index: f64,
    /// Frame rate (Hz)
    pub frame_rate: f64,
}

impl HarmonicImaging {
    /// Create new harmonic imaging system
    #[must_use]
    pub fn new(fundamental_freq: f64) -> Self {
        let harmonic_frequencies = vec![
            fundamental_freq * 2.0, // Second harmonic
            fundamental_freq * 1.5, // Ultraharmonic
            fundamental_freq * 0.5, // Subharmonic
        ];

        Self {
            harmonic_frequencies,
            parameters: HarmonicImagingParameters {
                transmit_freq: fundamental_freq,
                bandwidth: fundamental_freq * 0.5,
                mechanical_index: 0.1,
                frame_rate: 15.0,
            },
        }
    }

    /// Extract harmonic components from scattered signal
    #[must_use]
    pub fn extract_harmonics(&self, signal: &[f64], sample_rate: f64) -> Vec<f64> {
        self.harmonic_frequencies
            .iter()
            .map(|&freq| Self::extract_single_frequency(signal, freq, sample_rate))
            .collect()
    }

    /// Extract single frequency component using DFT
    fn extract_single_frequency(signal: &[f64], frequency: f64, sample_rate: f64) -> f64 {
        let n = signal.len();
        if n == 0 {
            return 0.0;
        }

        let d_phase = TWO_PI * frequency / sample_rate;
        let mut real = 0.0;
        let mut imag = 0.0;

        for (i, &sample) in signal.iter().enumerate() {
            let (s, c) = (d_phase * i as f64).sin_cos();
            real += sample * c;
            imag += sample * s;
        }

        real.hypot(imag) / n as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::numerical::MHZ_TO_HZ;

    #[test]
    fn test_compute_scattering_rarefaction_is_non_negative_and_symmetric() {
        let model = NonlinearScattering::new().unwrap();
        let pop = MicrobubblePopulation::new(1e5, 3e-6).unwrap();

        let pos = model
            .compute_scattering(&pop, 1e6, 1_000_000.0, MHZ_TO_HZ)
            .unwrap();
        let neg = model
            .compute_scattering(&pop, 1e6, -1_000_000.0, MHZ_TO_HZ)
            .unwrap();
        let zero = model.compute_scattering(&pop, 1e6, 0.0, MHZ_TO_HZ).unwrap();

        assert!(
            neg > 0.0,
            "scattering must stay positive during rarefaction"
        );
        assert!(
            neg > zero,
            "nonlinear enhancement must exceed linear value during rarefaction"
        );
        assert!(
            (pos - neg).abs() < 1e-12 * pos.max(1.0),
            "scattering must be symmetric in signed instantaneous pressure"
        );
    }
}
