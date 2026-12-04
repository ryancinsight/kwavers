//! Gaussian beam source implementation
//!
//! This source generates focused Gaussian beams commonly used in
//! medical imaging and optical applications.

use crate::{Source, SourceField};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_grid::Grid;
use kwavers_signal::Signal;
use leto::Array3;
use std::f64::consts::PI;
use std::fmt::Debug;
use std::sync::Arc;

/// Gaussian beam configuration
#[derive(Debug, Clone)]
pub struct GaussianConfig {
    /// Focal point position [x, y, z] in meters
    pub focal_point: (f64, f64, f64),
    /// Beam waist radius at focus (w0) in meters
    pub waist_radius: f64,
    /// Wavelength in meters
    pub wavelength: f64,
    /// Propagation direction (unit vector)
    pub direction: (f64, f64, f64),
    /// Source field type
    pub source_type: SourceField,
    /// Phase offset in radians
    pub phase: f64,
}

impl Default for GaussianConfig {
    fn default() -> Self {
        Self {
            focal_point: (0.0, 0.0, 0.0),
            waist_radius: 1.0e-3,       // 1mm waist radius
            wavelength: 1.5e-3,         // 1mm wavelength (1.5MHz in water)
            direction: (0.0, 0.0, 1.0), // Default: z-direction
            source_type: SourceField::Pressure,
            phase: 0.0,
        }
    }
}

/// Gaussian beam source implementation
#[derive(Debug)]
pub struct GaussianSource {
    config: GaussianConfig,
    signal: Arc<dyn Signal>,
    wave_number: f64,
    rayleigh_range: f64,
}

impl GaussianSource {
    /// Create a new Gaussian beam source
    pub fn new(config: GaussianConfig, signal: Arc<dyn Signal>) -> Self {
        let wave_number = TWO_PI / config.wavelength;
        let rayleigh_range = PI * config.waist_radius.powi(2) / config.wavelength;

        Self {
            config,
            signal,
            wave_number,
            rayleigh_range,
        }
    }

    /// Create a Gaussian source with default configuration
    pub fn new_default(signal: Arc<dyn Signal>) -> Self {
        Self::new(GaussianConfig::default(), signal)
    }

    /// Get the beam waist radius (w0)
    #[must_use]
    pub fn waist_radius(&self) -> f64 {
        self.config.waist_radius
    }

    /// Get the Rayleigh range (depth of focus)
    #[must_use]
    pub fn rayleigh_range(&self) -> f64 {
        self.rayleigh_range
    }

    /// Get the focal point position
    #[must_use]
    pub fn focal_point(&self) -> (f64, f64, f64) {
        self.config.focal_point
    }

    /// Calculate beam radius at distance z from focus
    fn beam_radius_at(&self, z: f64) -> f64 {
        self.config.waist_radius
            * (z / self.rayleigh_range)
                .mul_add(z / self.rayleigh_range, 1.0)
                .sqrt()
    }

    /// Calculate Gaussian amplitude at position (x, y, z)
    fn gaussian_amplitude(&self, x: f64, y: f64, z: f64) -> f64 {
        // Calculate distance from focal point
        let dx = x - self.config.focal_point.0;
        let dy = y - self.config.focal_point.1;
        let dz = z - self.config.focal_point.2;

        // Project onto the propagation plane (perpendicular to direction)
        let radial_distance = match self.config.direction {
            (_nx, _ny, nz) if nz.abs() > 0.5 => {
                // Mainly z-propagation: use x-y plane
                dx.hypot(dy)
            }
            (_nx, ny, _nz) if ny.abs() > 0.5 => {
                // Mainly y-propagation: use x-z plane
                dx.hypot(dz)
            }
            _ => {
                // Mainly x-propagation: use y-z plane
                dy.hypot(dz)
            }
        };

        // Distance along propagation direction
        let z_dist = match self.config.direction {
            (_nx, _ny, nz) if nz.abs() > 0.5 => dz,
            (_nx, ny, _nz) if ny.abs() > 0.5 => dy,
            _ => dx,
        };

        // Beam radius at this z position
        let w_z = self.beam_radius_at(z_dist);

        // Gaussian amplitude profile with power-conserving w0/w(z) factor.
        let amplitude = self.config.waist_radius / w_z
            * (-radial_distance.powi(2) / w_z.powi(2)).exp();

        // Gouy phase shift (negative sign for cos(kz - wt) convention).
        let gouy_phase = -(z_dist / self.rayleigh_range).atan();

        // Wavefront curvature radius R(z) = z*(1 + (zR/z)^2); infinite at waist.
        let inv_curvature = if z_dist.abs() < 1e-12 {
            0.0
        } else {
            let r_z = z_dist * (1.0 + (self.rayleigh_range / z_dist).powi(2));
            self.wave_number * radial_distance.powi(2) / (2.0 * r_z)
        };
        // Total phase including propagation, curvature, and Gouy phase.
        let total_phase =
            self.wave_number.mul_add(z_dist, gouy_phase + inv_curvature) + self.config.phase;

        amplitude * total_phase.cos()
    }
}

impl Source for GaussianSource {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);

        for ([i, j, k], val) in mask.indexed_iter_mut().expect("valid array layout") {
            let (x, y, z) = grid.coords(i, j, k);

            *val = self.gaussian_amplitude(x, y, z);
        }
    }

    fn add_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);

        for ([i, j, k], val) in mask.indexed_iter_mut().expect("valid array layout") {
            let (x, y, z) = grid.coords(i, j, k);

            *val += self.gaussian_amplitude(x, y, z);
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.signal.amplitude(t)
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        // Return the focal point
        vec![self.config.focal_point]
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        visitor(self.config.focal_point);
    }

    fn signal(&self) -> &dyn Signal {
        self.signal.as_ref()
    }

    fn source_type(&self) -> SourceField {
        self.config.source_type
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, _grid: &Grid) -> f64 {
        let spatial_amplitude = self.gaussian_amplitude(x, y, z);
        let temporal_amplitude = self.signal.amplitude(t);
        spatial_amplitude * temporal_amplitude
    }

    // ==================== Focal Properties Implementation ====================

    fn focal_point(&self) -> Option<(f64, f64, f64)> {
        Some(self.config.focal_point)
    }

    fn focal_depth(&self) -> Option<f64> {
        // For Gaussian beams, focal depth is typically measured from z=0 to focal point
        // along the propagation direction
        let (fx, fy, fz) = self.config.focal_point;
        let focal_distance = fz.mul_add(fz, fx.mul_add(fx, fy * fy)).sqrt();
        Some(focal_distance)
    }

    fn spot_size(&self) -> Option<f64> {
        // Spot size is the beam waist w0
        Some(self.config.waist_radius)
    }

    fn f_number(&self) -> Option<f64> {
        // For Gaussian beams, F# can be approximated from beam divergence
        // F# ≈ z_R / w0 = (π * w0² / λ) / w0 = π * w0 / λ
        let f_num = PI * self.config.waist_radius / self.config.wavelength;
        Some(f_num)
    }

    fn rayleigh_range(&self) -> Option<f64> {
        // Rayleigh range: z_R = π * w0² / λ
        Some(self.rayleigh_range)
    }

    fn numerical_aperture(&self) -> Option<f64> {
        // NA ≈ λ / (π * w0) for Gaussian beams
        // This is the approximate half-angle divergence
        let na = self.config.wavelength / (PI * self.config.waist_radius);
        Some(na.min(1.0)) // NA cannot exceed 1.0 in air/water
    }

    fn focal_gain(&self) -> Option<f64> {
        // For Gaussian beams, the intensity gain at focus depends on the
        // beam parameters. Approximate as the ratio of beam area at large
        // distance to area at waist: gain ≈ (w(z)/w0)² at far field
        // For simplicity, use a conservative estimate based on focusing geometry
        let gain = TWO_PI * self.rayleigh_range / self.config.wavelength;
        Some(gain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_signal::NullSignal;

    #[test]
    fn position_visitor_matches_focal_point_position() {
        let source = GaussianSource::new_default(Arc::new(NullSignal::new()));
        let mut visited = Vec::new();

        source.for_each_position(&mut |position| visited.push(position));

        assert_eq!(visited, source.positions());
        assert_eq!(visited, vec![source.focal_point()]);
    }
}

/// Builder pattern for Gaussian beam source
#[derive(Debug, Default)]
pub struct GaussianBuilder {
    config: GaussianConfig,
}

impl GaussianBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn focal_point(mut self, focal_point: (f64, f64, f64)) -> Self {
        self.config.focal_point = focal_point;
        self
    }

    #[must_use]
    pub fn waist_radius(mut self, waist_radius: f64) -> Self {
        self.config.waist_radius = waist_radius;
        self
    }

    #[must_use]
    pub fn wavelength(mut self, wavelength: f64) -> Self {
        self.config.wavelength = wavelength;
        self
    }

    #[must_use]
    pub fn direction(mut self, direction: (f64, f64, f64)) -> Self {
        self.config.direction = direction;
        self
    }

    #[must_use]
    pub fn source_type(mut self, source_type: SourceField) -> Self {
        self.config.source_type = source_type;
        self
    }

    #[must_use]
    pub fn phase(mut self, phase: f64) -> Self {
        self.config.phase = phase;
        self
    }

    pub fn build(self, signal: Arc<dyn Signal>) -> GaussianSource {
        GaussianSource::new(self.config, signal)
    }
}
