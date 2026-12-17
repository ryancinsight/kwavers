//! HarmonicTracker implementation.

use super::types::{HarmonicAnalysis, HarmonicConfig};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_physics::analytical::wave::shock_formation_distance;
use leto::{Array1, Array2};

/// Harmonic tracker for nonlinear propagation.
#[derive(Debug)]
pub struct HarmonicTracker {
    config: HarmonicConfig,
    history: Vec<HarmonicAnalysis>,
}

impl HarmonicTracker {
    /// Create new harmonic tracker. For a KZK run pass
    /// [`HarmonicConfig::for_kzk`] so the shock-distance prediction uses the
    /// run's medium; [`HarmonicConfig::default`] is water at 37 °C.
    #[must_use]
    pub fn new(config: HarmonicConfig) -> Self {
        Self {
            config,
            history: Vec::new(),
        }
    }

    /// Analyze harmonics from pressure time series.
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn analyze_harmonics(&self, pressure: &Array1<f64>) -> KwaversResult<HarmonicAnalysis> {
        if pressure.is_empty() {
            return Err(KwaversError::InvalidInput(
                "Pressure array is empty".to_owned(),
            ));
        }

        let mut analysis = HarmonicAnalysis::default();

        if self.config.enable_waveform {
            analysis = Self::analyze_waveform(pressure, analysis)?;
        }

        if self.config.enable_spectral {
            analysis = self.analyze_spectrum(pressure, analysis)?;
        }

        // The Fubini shock distance takes the peak source amplitude p₀, not
        // the RMS (Hamilton & Blackstock 1998 §4.3, eq. 4.3.5).
        if let Some(&fundamental_amplitude) = analysis.amplitudes.first() {
            if fundamental_amplitude > 0.0 {
                analysis.predicted_shock_distance =
                    self.predict_shock_distance(fundamental_amplitude);
            }
        }

        Ok(analysis)
    }

    /// Record analysis result.
    pub fn record_analysis(&mut self, analysis: HarmonicAnalysis) {
        self.history.push(analysis);
    }

    /// Get analysis history.
    #[must_use]
    pub fn history(&self) -> &[HarmonicAnalysis] {
        &self.history
    }

    /// Clear history.
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    /// Get configuration.
    #[must_use]
    pub fn config(&self) -> HarmonicConfig {
        self.config
    }

    /// Analyze spatial development of harmonics (2D field).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn analyze_harmonic_field(
        &self,
        pressure: &Array2<f64>,
    ) -> KwaversResult<Vec<HarmonicAnalysis>> {
        let mut analyses = Vec::new();

        for column in pressure.columns().map_err(|err| {
            KwaversError::InvalidInput(format!("invalid harmonic pressure field: {err}"))
        })? {
            let line = column.to_contiguous();
            if let Ok(analysis) = self.analyze_harmonics(&line) {
                analyses.push(analysis);
            }
        }

        Ok(analyses)
    }

    // --- Private helpers ---

    fn analyze_waveform(
        pressure: &Array1<f64>,
        mut analysis: HarmonicAnalysis,
    ) -> KwaversResult<HarmonicAnalysis> {
        let n = (pressure.len()) as f64;

        let mean = pressure.iter().sum::<f64>() / n;
        let variance = pressure.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        let rms = variance.sqrt();

        analysis.rms_total = rms;

        let peak = pressure.iter().map(|x| x.abs()).fold(0.0, f64::max);
        if rms > 1e-10 {
            analysis.crest_factor = peak / rms;
        }

        if rms > 1e-10 {
            let m3 = pressure.iter().map(|x| (x - mean).powi(3)).sum::<f64>() / n;
            analysis.skewness = m3 / rms.powi(3);
        }

        if rms > 1e-10 {
            let m4 = pressure.iter().map(|x| (x - mean).powi(4)).sum::<f64>() / n;
            analysis.kurtosis = m4 / rms.powi(4) - 3.0;
        }

        Ok(analysis)
    }

    fn analyze_spectrum(
        &self,
        pressure: &Array1<f64>,
        mut analysis: HarmonicAnalysis,
    ) -> KwaversResult<HarmonicAnalysis> {
        let _n = (pressure.len()) as f64;
        let dt = 1.0 / self.config.sampling_rate;

        let mut frequencies = Vec::new();
        let mut amplitudes = Vec::new();
        let mut power = Vec::new();

        for harmonic in 1..=self.config.max_harmonic {
            let freq = self.config.frequency * harmonic as f64;
            frequencies.push(freq);

            let amplitude = Self::extract_harmonic_amplitude(pressure, freq, dt)?;
            amplitudes.push(amplitude);
            power.push(amplitude * amplitude);
        }

        if !amplitudes.is_empty() && amplitudes[0] > 1e-10 {
            let fundamental_power = power[0];
            let harmonic_power: f64 = power.iter().skip(1).sum();

            // A sinusoid of peak amplitude A has RMS A/√2.
            analysis.rms_fundamental = amplitudes[0] * std::f64::consts::FRAC_1_SQRT_2;
            analysis.thd = (harmonic_power / fundamental_power).sqrt() * 100.0;

            if fundamental_power > 0.0 {
                analysis.energy_ratio = harmonic_power / fundamental_power;
            }
        }

        analysis.frequencies = frequencies;
        analysis.amplitudes = amplitudes;
        analysis.power = power;

        Ok(analysis)
    }

    /// Peak amplitude (Pa) of the component at `frequency` in `pressure`.
    ///
    /// For `p[n] = A·sin(2πf·n·dt + φ)` over whole periods the single-bin DFT
    /// gives `|Σ p[n] e^{−i2πf n dt}| = A·N/2`, so the one-sided amplitude is
    /// `2·|Σ|/N` (Oppenheim & Schafer, *Discrete-Time Signal Processing*,
    /// 3rd ed., §8.1). At the Nyquist frequency the bin is its own mirror
    /// and the factor is 1.
    pub(super) fn extract_harmonic_amplitude(
        pressure: &Array1<f64>,
        frequency: f64,
        dt: f64,
    ) -> KwaversResult<f64> {
        if pressure.is_empty() || frequency <= 0.0 {
            return Ok(0.0);
        }

        let mut cos_acc = 0.0;
        let mut sin_acc = 0.0;

        for (i, &p) in pressure.iter().enumerate() {
            let phase = TWO_PI * frequency * (i as f64) * dt;
            cos_acc += p * phase.cos();
            sin_acc += p * phase.sin();
        }

        let nyquist = 0.5 / dt;
        let one_sided = if (frequency - nyquist).abs() <= 1e-12 * nyquist {
            1.0
        } else {
            2.0
        };
        let amplitude = one_sided * cos_acc.hypot(sin_acc) / (pressure.len()) as f64;
        Ok(amplitude)
    }

    pub(super) fn predict_shock_distance(&self, pressure_amplitude: f64) -> Option<f64> {
        if pressure_amplitude <= 0.0 {
            return None;
        }

        // Plane-wave shock-formation distance x̄ = ρ₀c₀³/(β·ω₀·p₀), β = 1 + B/(2A)
        // (Hamilton & Blackstock 1998, §4.3, eq. 4.3.5), in the configured
        // medium (#1842).
        let beta: f64 = 1.0 + self.config.b_a / 2.0;
        let z_shock = shock_formation_distance(
            pressure_amplitude,
            self.config.frequency,
            self.config.c0,
            self.config.rho0,
            beta,
        );

        Some(z_shock)
    }
}
