//! Fiber optic source implementations
//!
//! This module provides fiber optic light sources for optical simulations.

use crate::optical::OpticalSource;

/// Fiber optic configuration
#[derive(Debug, Clone)]
pub struct FiberConfig {
    /// Core diameter (m)
    pub core_diameter: f64,
    /// Numerical aperture
    pub numerical_aperture: f64,
    /// Wavelength (m)
    pub wavelength: f64,
    /// Output power (W)
    pub output_power: f64,
}

impl Default for FiberConfig {
    fn default() -> Self {
        Self {
            core_diameter: 50e-6, // 50 μm core
            numerical_aperture: 0.22,
            wavelength: 850e-9, // 850 nm
            output_power: 0.1,  // 100 mW
        }
    }
}

/// Fiber optic source
#[derive(Debug)]
pub struct FiberSource {
    config: FiberConfig,
    position: (f64, f64, f64),
}

impl FiberSource {
    /// Create a new fiber optic source
    #[must_use]
    pub fn new(config: FiberConfig, position: (f64, f64, f64)) -> Self {
        Self { config, position }
    }
}

impl OpticalSource for FiberSource {
    fn optical_power(&self, _t: f64) -> f64 {
        self.config.output_power
    }

    fn wavelength(&self) -> f64 {
        self.config.wavelength
    }

    fn beam_profile(&self, x: f64, y: f64, z: f64) -> f64 {
        // Gaussian fiber output expanding with NA along +z: w(z) = w₀ + |z| * tan(asin(NA)).
        let dx = x - self.position.0;
        let dy = y - self.position.1;
        let dz = z - self.position.2;
        if dz < 0.0 {
            return 0.0;
        }
        let r_perp_sq = dx.mul_add(dx, dy * dy);
        let w0 = self.config.core_diameter * 0.5;
        let na = self.config.numerical_aperture.clamp(0.0, 0.999);
        let tan_theta = na / (1.0 - na * na).sqrt();
        let w = w0 + dz * tan_theta;
        if w > 0.0 {
            (-2.0 * r_perp_sq / (w * w)).exp()
        } else {
            0.0
        }
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        vec![self.position]
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        visitor(self.position);
    }
}
