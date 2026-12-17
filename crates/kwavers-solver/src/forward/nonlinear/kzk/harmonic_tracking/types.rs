//! Types for harmonic tracking: config, model, and analysis result.

use crate::forward::nonlinear::kzk::KZKConfig;
use kwavers_core::constants::fundamental::{DENSITY_WATER_37C, SOUND_SPEED_WATER_37C};
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::tissue_acoustics::B_OVER_A_WATER_37C;

/// Harmonic analysis configuration.
///
/// For a KZK run build it with [`HarmonicConfig::for_kzk`], which takes the
/// carrier frequency and the medium's c₀, ρ₀ and B/A from the run's
/// [`KZKConfig`]. [`HarmonicConfig::default`] describes water at 37 °C, so a
/// config built from it (including `HarmonicConfig { .., ..Default::default() }`)
/// predicts shock distances for water whatever medium the field came from.
#[derive(Debug, Clone, Copy)]
pub struct HarmonicConfig {
    /// Operating frequency (Hz)
    pub frequency: f64,
    /// Maximum harmonic to track (e.g., 5 tracks 1f–5f)
    pub max_harmonic: usize,
    /// Sampling rate for waveform analysis (Hz)
    pub sampling_rate: f64,
    /// FFT buffer size (should be power of 2)
    pub fft_size: usize,
    /// Enable spectral analysis
    pub enable_spectral: bool,
    /// Enable time-domain waveform analysis
    pub enable_waveform: bool,
    /// Prediction model (Pierson or weakly nonlinear)
    pub prediction_model: PredictionModel,
    /// Medium nonlinearity parameter (B/A)
    pub b_a: f64,
    /// Medium small-signal sound speed c₀ (m/s)
    pub c0: f64,
    /// Medium ambient density ρ₀ (kg/m³)
    pub rho0: f64,
}

impl HarmonicConfig {
    /// Harmonic-analysis settings for the medium a KZK run propagates through.
    /// Use this constructor for KZK runs rather than [`HarmonicConfig::default`],
    /// which assumes water at 37 °C.
    ///
    /// Copies the carrier frequency and the medium's ρ₀, c₀ and B/A from
    /// `config` (which [`crate::forward::nonlinear::kzk::KzkPlugin`] fills
    /// from the [`kwavers_medium::Medium`]), and keeps the other defaults.
    #[must_use]
    pub fn for_kzk(config: &KZKConfig) -> Self {
        Self {
            frequency: config.frequency,
            b_a: config.b_over_a,
            c0: config.c0,
            rho0: config.rho0,
            ..Self::default()
        }
    }
}

/// Prediction models for harmonic development.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionModel {
    /// Pierson's rule for shock distance
    Pierson,
    /// Weakly nonlinear approximation
    WeaklyNonlinear,
    /// Burgers equation model
    Burgers,
}

impl Default for HarmonicConfig {
    /// A 1 MHz carrier in water at 37 °C (c₀ = 1524 m/s, ρ₀ = 993.3 kg/m³,
    /// B/A = 5.0). For a KZK run use [`HarmonicConfig::for_kzk`], which reads
    /// the medium from the run's [`KZKConfig`].
    fn default() -> Self {
        Self {
            frequency: MHZ_TO_HZ, // 1 MHz
            max_harmonic: 5,
            sampling_rate: 100.0 * MHZ_TO_HZ, // 100 MHz
            fft_size: 512,
            enable_spectral: true,
            enable_waveform: true,
            prediction_model: PredictionModel::Pierson,
            // One medium state, water at 37 °C: B/A (Duck 1990; β = 1 + B/2A
            // = 3.5 is derived from it in `predict_shock_distance`), c₀ and ρ₀.
            b_a: B_OVER_A_WATER_37C,
            c0: SOUND_SPEED_WATER_37C,
            rho0: DENSITY_WATER_37C,
        }
    }
}

/// Results from harmonic analysis.
#[derive(Debug, Clone)]
pub struct HarmonicAnalysis {
    /// Harmonic frequencies analyzed (Hz)
    pub frequencies: Vec<f64>,
    /// One-sided peak harmonic amplitudes (Pa): `A` for `A·sin(nωt)`
    pub amplitudes: Vec<f64>,
    /// Harmonic power (Pa²)
    pub power: Vec<f64>,
    /// Total Harmonic Distortion (%)
    pub thd: f64,
    /// Fundamental RMS (Pa): `amplitudes[0] / √2`
    pub rms_fundamental: f64,
    /// Total RMS (Pa)
    pub rms_total: f64,
    /// Crest factor (peak/RMS)
    pub crest_factor: f64,
    /// Waveform skewness (asymmetry indicator)
    pub skewness: f64,
    /// Kurtosis (peakedness indicator)
    pub kurtosis: f64,
    /// Predicted shock distance (m)
    pub predicted_shock_distance: Option<f64>,
    /// Energy ratio (2f+3f+...)/1f
    pub energy_ratio: f64,
}

impl Default for HarmonicAnalysis {
    fn default() -> Self {
        Self {
            frequencies: Vec::new(),
            amplitudes: Vec::new(),
            power: Vec::new(),
            thd: 0.0,
            rms_fundamental: 0.0,
            rms_total: 0.0,
            crest_factor: 0.0,
            skewness: 0.0,
            kurtosis: 0.0,
            predicted_shock_distance: None,
            energy_ratio: 0.0,
        }
    }
}
