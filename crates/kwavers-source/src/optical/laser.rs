//! Laser source implementations
//!
//! This module provides Gaussian laser beam sources for optical simulations.

use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_signal::{Signal, TimeVaryingSignal};

/// Laser configuration
#[derive(Debug, Clone)]
pub struct LaserConfig {
    /// Wavelength (m)
    pub wavelength: f64,
    /// Beam waist radius (m)
    pub beam_waist: f64,
    /// Peak power (W)
    pub peak_power: f64,
    /// Pulse duration (s)
    pub pulse_duration: f64,
    /// Repetition rate (Hz)
    pub repetition_rate: f64,
}

impl Default for LaserConfig {
    fn default() -> Self {
        Self {
            wavelength: 800e-9,         // 800 nm (near-infrared)
            beam_waist: 1e-3,           // 1 mm beam waist
            peak_power: 1.0,            // 1 W peak power
            pulse_duration: 1e-9,       // 1 ns pulse
            repetition_rate: MHZ_TO_HZ, // 1 MHz repetition rate
        }
    }
}

/// Gaussian laser source
#[derive(Debug)]
pub struct GaussianLaser {
    config: LaserConfig,
    position: (f64, f64, f64),
    direction: (f64, f64, f64),
    signal: TimeVaryingSignal,
}

impl GaussianLaser {
    /// Create a new Gaussian laser source
    #[must_use]
    pub fn new(config: LaserConfig, position: (f64, f64, f64), direction: (f64, f64, f64)) -> Self {
        // Bound pulse buffer size (avoid multi-GB allocations for long pulses).
        const MAX_PULSE_SAMPLES: usize = 16_384;
        let ideal_samples = (config.pulse_duration / 1e-12).round() as usize;
        let n_samples = ideal_samples.clamp(1, MAX_PULSE_SAMPLES);
        let sample_dt = if config.pulse_duration > 0.0 {
            config.pulse_duration / n_samples as f64
        } else {
            1e-12
        };
        let pulse_signal = vec![1.0; n_samples];
        let signal = TimeVaryingSignal::new(pulse_signal, sample_dt);

        // Normalize beam direction once at construction.
        let dir_norm = direction
            .2
            .mul_add(
                direction.2,
                direction.0.mul_add(direction.0, direction.1 * direction.1),
            )
            .sqrt();
        let direction = if dir_norm > 0.0 {
            (
                direction.0 / dir_norm,
                direction.1 / dir_norm,
                direction.2 / dir_norm,
            )
        } else {
            (0.0, 0.0, 1.0)
        };

        Self {
            config,
            position,
            direction,
            signal,
        }
    }

    /// Get beam profile at a point using the 1/e² beam waist convention:
    /// `I(r) = exp(-2 r² / w²)`.
    #[must_use]
    pub fn beam_profile(&self, x: f64, y: f64, z: f64) -> f64 {
        let dx = x - self.position.0;
        let dy = y - self.position.1;
        let dz = z - self.position.2;

        // Project onto plane perpendicular to unit beam direction
        let dot = dz.mul_add(
            self.direction.2,
            dx.mul_add(self.direction.0, dy * self.direction.1),
        );
        let proj_x = dot.mul_add(-self.direction.0, dx);
        let proj_y = dot.mul_add(-self.direction.1, dy);
        let proj_z = dot.mul_add(-self.direction.2, dz);

        let r_sq = proj_z.mul_add(proj_z, proj_x.mul_add(proj_x, proj_y * proj_y));
        let waist_squared = self.config.beam_waist * self.config.beam_waist;
        if waist_squared > 0.0 {
            (-2.0 * r_sq / waist_squared).exp()
        } else {
            0.0
        }
    }
}

impl super::OpticalSource for GaussianLaser {
    fn optical_power(&self, t: f64) -> f64 {
        self.config.peak_power * self.signal.amplitude(t)
    }

    fn wavelength(&self) -> f64 {
        self.config.wavelength
    }

    fn beam_profile(&self, x: f64, y: f64, z: f64) -> f64 {
        self.beam_profile(x, y, z)
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        vec![self.position]
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        visitor(self.position);
    }
}

/// Laser source implementation
#[derive(Debug)]
pub struct LaserSource {
    /// Retained to uphold `GaussianLaser` lifetime for trait-object callers.
    _laser: GaussianLaser,
}

impl LaserSource {
    #[must_use]
    pub fn new(config: LaserConfig, position: (f64, f64, f64), direction: (f64, f64, f64)) -> Self {
        Self {
            _laser: GaussianLaser::new(config, position, direction),
        }
    }
}
