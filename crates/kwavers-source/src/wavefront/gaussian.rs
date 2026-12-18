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

/// Fundamental paraxial Gaussian beam of waist `w₀` at wavelength `λ`.
///
/// For propagation `exp(i(kz − ωt))` the solution of the paraxial wave
/// equation `∇⊥²a + 2ik·∂a/∂z = 0` (Siegman 1986, *Lasers*, ch. 17,
/// "Physical properties of Gaussian beams") is
///
/// ```text
/// u(r, z) = (w₀/w(z))·exp(−r²/w(z)²)·exp(i(kz + k r²/(2R(z)) − arctan(z/z_R)))
/// z_R = π w₀²/λ,   w(z) = w₀·√(1 + (z/z_R)²),   1/R(z) = z/(z² + z_R²)
/// ```
///
/// with `z` measured from the waist along the axis and `r` from the axis.
/// [`GaussianSource`] and the `kwavers-solver` validation reference evaluate
/// the beam through this one type (#1274, #1882).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParaxialGaussianBeam {
    wave_number: f64,
    waist_radius: f64,
    rayleigh_range: f64,
}

impl ParaxialGaussianBeam {
    /// Beam of waist radius `waist_radius` at `wavelength` (both in metres).
    #[must_use]
    pub fn new(wavelength: f64, waist_radius: f64) -> Self {
        Self {
            wave_number: TWO_PI / wavelength,
            waist_radius,
            rayleigh_range: PI * waist_radius.powi(2) / wavelength,
        }
    }

    /// Wave number `k = 2π/λ` \[rad/m].
    #[must_use]
    pub fn wave_number(&self) -> f64 {
        self.wave_number
    }

    /// Rayleigh range `z_R = π w₀²/λ` \[m].
    #[must_use]
    pub fn rayleigh_range(&self) -> f64 {
        self.rayleigh_range
    }

    /// Beam radius `w(z) = w₀·√(1 + (z/z_R)²)` at axial distance `axial`
    /// from the waist \[m].
    #[must_use]
    pub fn width(&self, axial: f64) -> f64 {
        self.waist_radius * (axial / self.rayleigh_range).hypot(1.0)
    }

    /// Gouy phase `ψ(z) = arctan(z/z_R)` \[rad]; the field's phase lags the
    /// plane wave `kz` by it.
    #[must_use]
    pub fn gouy_phase(&self, axial: f64) -> f64 {
        (axial / self.rayleigh_range).atan()
    }

    /// Inverse wavefront radius of curvature `1/R(z) = z/(z² + z_R²)`
    /// \[1/m], zero at the waist.
    #[must_use]
    pub fn inverse_curvature_radius(&self, axial: f64) -> f64 {
        let scale = axial.hypot(self.rayleigh_range);
        (axial / scale) / scale
    }

    /// Wavefront radius of curvature `R(z) = z·(1 + (z_R/z)²)` \[m],
    /// infinite (a plane wavefront) at the waist.
    #[must_use]
    pub fn radius_of_curvature(&self, axial: f64) -> f64 {
        self.inverse_curvature_radius(axial).recip()
    }

    /// Envelope `(w₀/w)·exp(−r²/w²)` and phase `kz + k r²/(2R) − ψ(z)` at
    /// squared distance `radial_sq` from the axis and signed distance `axial`
    /// from the waist.
    #[must_use]
    pub fn amplitude_and_phase(&self, radial_sq: f64, axial: f64) -> (f64, f64) {
        let axial_ratio = axial / self.rayleigh_range;
        let width_ratio = axial_ratio.hypot(1.0);
        let radius = self.waist_radius * width_ratio;
        let amplitude = (-radial_sq / radius.powi(2)).exp() / width_ratio;
        let curvature_phase =
            0.5 * self.wave_number * radial_sq * self.inverse_curvature_radius(axial);
        let phase = self
            .wave_number
            .mul_add(axial, curvature_phase - axial_ratio.atan());
        (amplitude, phase)
    }
}

/// Gaussian beam source implementation
#[derive(Debug)]
pub struct GaussianSource {
    config: GaussianConfig,
    signal: Arc<dyn Signal>,
    beam: ParaxialGaussianBeam,
    direction: (f64, f64, f64),
}

impl GaussianSource {
    /// Create a new Gaussian beam source
    pub fn new(config: GaussianConfig, signal: Arc<dyn Signal>) -> Self {
        let beam = ParaxialGaussianBeam::new(config.wavelength, config.waist_radius);
        let (nx, ny, nz) = config.direction;
        let norm = nx.hypot(ny).hypot(nz);
        let direction = if norm.is_finite() && norm > 0.0 {
            (nx / norm, ny / norm, nz / norm)
        } else {
            (1.0, 0.0, 0.0)
        };

        Self {
            config,
            signal,
            beam,
            direction,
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
        self.beam.rayleigh_range()
    }

    /// Get the focal point position
    #[must_use]
    pub fn focal_point(&self) -> (f64, f64, f64) {
        self.config.focal_point
    }

    /// Calculate Gaussian amplitude at position (x, y, z).
    fn gaussian_amplitude(&self, x: f64, y: f64, z: f64) -> f64 {
        let dx = x - self.config.focal_point.0;
        let dy = y - self.config.focal_point.1;
        let dz = z - self.config.focal_point.2;
        let (nx, ny, nz) = self.direction;
        let axial = nx.mul_add(dx, ny.mul_add(dy, nz * dz));
        let rx = (-axial).mul_add(nx, dx);
        let ry = (-axial).mul_add(ny, dy);
        let rz = (-axial).mul_add(nz, dz);
        let radial_sq = rx.mul_add(rx, ry.mul_add(ry, rz * rz));

        let (amplitude, phase) = self.beam.amplitude_and_phase(radial_sq, axial);
        let phase = phase + self.config.phase;

        amplitude * phase.cos()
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
        // The beam has no explicit aperture plane, so use the origin as reference.
        let (fx, fy, fz) = self.config.focal_point;
        let (nx, ny, nz) = self.direction;
        Some(nx.mul_add(fx, ny.mul_add(fy, nz * fz)).abs())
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
        Some(self.beam.rayleigh_range())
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
        let gain = TWO_PI * self.beam.rayleigh_range() / self.config.wavelength;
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

    #[test]
    fn gaussian_transverse_power_is_conserved_away_from_the_waist() {
        let signal = Arc::new(NullSignal::new());
        let config = GaussianConfig {
            waist_radius: 2e-3,
            ..GaussianConfig::default()
        };
        let in_phase = GaussianSource::new(config.clone(), signal.clone());
        let quadrature = GaussianSource::new(
            GaussianConfig {
                phase: PI / 2.0,
                ..config
            },
            signal,
        );
        let dr = in_phase.waist_radius() / 128.0;
        let plane_power = |z| {
            (0_u32..2048)
                .map(|i| {
                    let radius = (f64::from(i) + 0.5) * dr;
                    let re = in_phase.gaussian_amplitude(radius, 0.0, z);
                    let im = quadrature.gaussian_amplitude(radius, 0.0, z);
                    TWO_PI * radius * dr * (re * re + im * im)
                })
                .sum::<f64>()
        };
        let waist_power = plane_power(0.0);
        for z in [
            -in_phase.rayleigh_range(),
            in_phase.rayleigh_range(),
            3.0 * in_phase.rayleigh_range(),
        ] {
            let ratio = plane_power(z) / waist_power;
            assert!((ratio - 1.0).abs() < 2e-5, "power ratio {ratio} at z={z}");
        }
    }

    #[test]
    fn gaussian_oblique_source_has_curved_phase_and_signed_gouy_shift() {
        use kwavers_signal::SineWave;

        let waist = 2e-3;
        let wavelength = 1.5e-3;
        let phase_offset = 0.29;
        let focal_point = (1e-3, -2e-3, 3e-3);
        let source = GaussianSource::new(
            GaussianConfig {
                focal_point,
                waist_radius: waist,
                wavelength,
                direction: (0.6, 0.0, 0.8),
                phase: phase_offset,
                ..GaussianConfig::default()
            },
            Arc::new(SineWave::new(1e6, 1.0, PI / 2.0)),
        );
        let grid = Grid::new(2, 2, 2, 1e-3, 1e-3, 1e-3).unwrap();
        let rayleigh = PI * waist * waist / wavelength;
        let wave_number = TWO_PI / wavelength;
        for z in [-rayleigh, 0.0, rayleigh] {
            for r in [0.0, waist] {
                let x = focal_point.0 + 0.6 * z + 0.8 * r;
                let y = focal_point.1;
                let world_z = focal_point.2 + 0.8 * z - 0.6 * r;
                let radius = waist * (1.0 + (z / rayleigh).powi(2)).sqrt();
                let curvature = if z == 0.0 {
                    0.0
                } else {
                    let radius_of_curvature = z * (1.0 + (rayleigh / z).powi(2));
                    wave_number * r * r / (2.0 * radius_of_curvature)
                };
                let phase = wave_number * z - (z / rayleigh).atan() + curvature + phase_offset;
                let expected = (waist / radius) * (-(r / radius).powi(2)).exp() * phase.cos();
                let actual = source.get_source_term(0.0, x, y, world_z, &grid);
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "z={z}, r={r}: {actual} != {expected}"
                );
            }
        }
        assert!((source.focal_depth().unwrap() - 3e-3).abs() < 1e-14);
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
