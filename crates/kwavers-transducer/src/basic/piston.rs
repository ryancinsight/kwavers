//! Piston source implementation
//!
//! This source models a planar piston transducer that generates
//! acoustic waves from a flat surface.
//!
//! The source's spatial support is the piston disc: points within the
//! radius of the center, confined axially to the one-grid-cell-thick slab
//! `|(p − c) · n̂| ≤ Δ/2` in the plane through the center perpendicular to
//! the normal. Δ is the cell's projected width along that normal:
//! `|nx| dx + |ny| dy + |nz| dz`. This reduces to one grid cell for
//! axis-aligned pistons and is invariant under normal reversal.

use kwavers_grid::Grid;
use kwavers_math::{apodization::gaussian_weight, ApodizationType};
use kwavers_signal::Signal;
use kwavers_source::{Source, SourceField};
use leto::Array3;
use std::fmt::Debug;
use std::sync::Arc;

/// Piston source configuration
#[derive(Debug, Clone)]
pub struct PistonConfig {
    /// Center position of the piston [x, y, z] in meters
    pub center: (f64, f64, f64),
    /// Diameter of the piston in meters
    pub diameter: f64,
    /// Normal direction (unit vector pointing outward)
    pub normal: (f64, f64, f64),
    /// Source field type
    pub source_type: SourceField,
    /// Apodization function (uniform by default)
    pub apodization: PistonApodization,
}

impl Default for PistonConfig {
    fn default() -> Self {
        Self {
            center: (0.0, 0.0, 0.0),
            diameter: 10.0e-3,       // 10mm diameter
            normal: (0.0, 0.0, 1.0), // Default: z-direction
            source_type: SourceField::Pressure,
            apodization: PistonApodization::Uniform,
        }
    }
}

/// Apodization types for piston sources
#[derive(Debug, Clone, Copy, Default)]
pub enum PistonApodization {
    /// Uniform illumination across the piston
    #[default]
    Uniform,
    /// Gaussian apodization with physical standard deviation in meters.
    Gaussian { sigma: f64 },
    /// Raised-cosine taper from unity at the centre to zero at the rim.
    Cosine,
    /// Custom apodization function
    ///
    /// The function receives `(x, y, z, cx, cy, cz)` (evaluation point and
    /// piston center, in meters). Its return value is used only inside
    /// the piston disc and axial slab, like the built-in apodizations.
    Custom {
        function: fn(f64, f64, f64, f64, f64, f64) -> f64,
    },
}

/// Piston source implementation
#[derive(Debug)]
pub struct PistonSource {
    config: PistonConfig,
    signal: Arc<dyn Signal>,
    radius: f64,
    unit_normal: (f64, f64, f64),
}

impl PistonSource {
    /// Create a new piston source.
    ///
    /// # Panics
    /// Panics if the normal is zero or nonfinite, the diameter is nonpositive
    /// or nonfinite, or the center is nonfinite.
    pub fn new(config: PistonConfig, signal: Arc<dyn Signal>) -> Self {
        assert!(
            config.diameter.is_finite() && config.diameter > 0.0,
            "invalid piston diameter"
        );
        let (cx, cy, cz) = config.center;
        assert!(
            cx.is_finite() && cy.is_finite() && cz.is_finite(),
            "invalid piston center"
        );
        let (nx, ny, nz) = config.normal;
        let scale = nx.abs().max(ny.abs()).max(nz.abs());
        assert!(
            nx.is_finite() && ny.is_finite() && nz.is_finite() && scale > 0.0,
            "invalid piston normal"
        );
        let (nx, ny, nz) = (nx / scale, ny / scale, nz / scale);
        let norm = nx.hypot(ny).hypot(nz);
        let unit_normal = (nx / norm, ny / norm, nz / norm);
        let radius = config.diameter / 2.0;
        Self {
            config,
            signal,
            radius,
            unit_normal,
        }
    }

    /// Create a piston source with default configuration
    pub fn new_default(signal: Arc<dyn Signal>) -> Self {
        Self::new(PistonConfig::default(), signal)
    }

    /// Get the piston radius
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Get the piston diameter
    #[must_use]
    pub fn diameter(&self) -> f64 {
        self.config.diameter
    }

    /// Get the piston center position
    #[must_use]
    pub fn center(&self) -> (f64, f64, f64) {
        self.config.center
    }

    /// Calculate apodization weight at a given position
    fn apodization_weight(&self, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        // Calculate distance from center in the piston plane
        let dx = x - self.config.center.0;
        let dy = y - self.config.center.1;
        let dz = z - self.config.center.2;

        let (nx, ny, nz) = self.unit_normal;
        let axial_offset = nx.mul_add(dx, ny.mul_add(dy, nz * dz));
        let axial_thickness = nx
            .abs()
            .mul_add(grid.dx, ny.abs().mul_add(grid.dy, nz.abs() * grid.dz));
        if axial_offset.abs() > axial_thickness / 2.0 {
            return 0.0;
        }

        // Subtract the actual normal projection, not a coordinate-axis
        // surrogate. The projected vector also avoids cancellation in
        // |d|² - (n·d)² near the normal axis.
        let radial_distance = (-nx)
            .mul_add(axial_offset, dx)
            .hypot((-ny).mul_add(axial_offset, dy))
            .hypot((-nz).mul_add(axial_offset, dz));
        if radial_distance > self.radius {
            return 0.0;
        }

        match self.config.apodization {
            PistonApodization::Uniform => 1.0,
            PistonApodization::Gaussian { sigma } => gaussian_weight(radial_distance, sigma),
            PistonApodization::Cosine => {
                ApodizationType::Hanning.radial_weight(radial_distance / self.radius)
            }
            PistonApodization::Custom { function } => function(
                x,
                y,
                z,
                self.config.center.0,
                self.config.center.1,
                self.config.center.2,
            ),
        }
    }
}

impl Source for PistonSource {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);

        for ([i, j, k], val) in mask.indexed_iter_mut().expect("valid") {
            let (x, y, z) = grid.coords(i, j, k);

            *val = self.apodization_weight(x, y, z, grid);
        }
    }

    fn add_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);

        for ([i, j, k], val) in mask.indexed_iter_mut().expect("valid") {
            let (x, y, z) = grid.coords(i, j, k);

            *val += self.apodization_weight(x, y, z, grid);
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.signal.amplitude(t)
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        // Return the center position
        vec![self.config.center]
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        visitor(self.config.center);
    }

    fn signal(&self) -> &dyn Signal {
        self.signal.as_ref()
    }

    fn source_type(&self) -> SourceField {
        self.config.source_type
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        let weight = self.apodization_weight(x, y, z, grid);
        weight * self.signal.amplitude(t)
    }
}

/// Builder pattern for piston source
#[derive(Debug, Default)]
pub struct PistonBuilder {
    config: PistonConfig,
}

impl PistonBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn center(mut self, center: (f64, f64, f64)) -> Self {
        self.config.center = center;
        self
    }

    #[must_use]
    pub fn diameter(mut self, diameter: f64) -> Self {
        self.config.diameter = diameter;
        self
    }

    #[must_use]
    pub fn normal(mut self, normal: (f64, f64, f64)) -> Self {
        self.config.normal = normal;
        self
    }

    #[must_use]
    pub fn source_type(mut self, source_type: SourceField) -> Self {
        self.config.source_type = source_type;
        self
    }

    #[must_use]
    pub fn apodization(mut self, apodization: PistonApodization) -> Self {
        self.config.apodization = apodization;
        self
    }

    /// Build the piston source.
    ///
    /// # Panics
    /// Panics if its geometry is invalid (see [`PistonSource::new`]).
    pub fn build(self, signal: Arc<dyn Signal>) -> PistonSource {
        PistonSource::new(self.config, signal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_signal::NullSignal;

    #[test]
    fn cosine_mask_tapers_to_zero_without_inverting_the_outer_aperture() {
        let grid = Grid::new(6, 2, 2, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
        let piston = PistonBuilder::new()
            .diameter(8.0e-3)
            .apodization(PistonApodization::Cosine)
            .build(Arc::new(NullSignal));

        let mask = piston.create_mask(&grid);
        let radial = [0, 1, 2, 3, 4, 5].map(|i| mask[[i, 0, 0]]);
        assert_eq!(radial[0], 1.0);
        assert!((radial[2] - 0.5).abs() < 1.0e-12);
        assert!(radial[3] > 0.0);
        assert_eq!(&radial[4..], &[0.0, 0.0]);
        assert!(radial[..5].windows(2).all(|pair| pair[0] > pair[1]));
    }

    #[test]
    fn mask_is_confined_to_the_piston_plane_for_each_orientation() {
        use kwavers_signal::SineWave;

        // 9×9×9 grid at 1 mm spacing; piston centre on the central grid
        // point, radius 2 mm, uniform apodization. For every orientation
        // the mask must vanish at every point off the single grid plane
        // through the centre perpendicular to the normal — before the fix
        // the mask was an infinite cylinder along the axis, so the
        // off-plane assertions below all read 1.0.
        let grid = Grid::new(9, 9, 9, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
        let centre = (4.0e-3, 4.0e-3, 4.0e-3);

        // (normal, index of the axis along the normal)
        let cases = [
            ((1.0, 0.0, 0.0), 0_usize),
            ((0.0, 1.0, 0.0), 1_usize),
            ((0.0, 0.0, 1.0), 2_usize),
        ];
        // Map (in-plane a, in-plane b, axial index) to a grid index for the
        // orientation whose normal is `axis`.
        let idx = |axis: usize, a: usize, b: usize, axial: usize| -> [usize; 3] {
            match axis {
                0 => [axial, a, b],
                1 => [a, axial, b],
                _ => [a, b, axial],
            }
        };

        for (normal, axis) in cases {
            let piston = PistonBuilder::new()
                .center(centre)
                .diameter(4.0e-3)
                .normal(normal)
                .build(Arc::new(NullSignal));
            let mask = piston.create_mask(&grid);

            // Every off-plane point is zero, at any radial position.
            for axial in [0_usize, 2, 5, 6, 8] {
                for a in 0..9 {
                    for b in 0..9 {
                        assert_eq!(
                            mask[idx(axis, a, b, axial)],
                            0.0,
                            "normal {normal:?}: mask leaks off-plane at axial index {axial}"
                        );
                    }
                }
            }
            // In-plane: centre and rim are on, outside the rim is off.
            assert_eq!(mask[idx(axis, 4, 4, 4)], 1.0, "normal {normal:?}: centre");
            assert_eq!(mask[idx(axis, 6, 4, 4)], 1.0, "normal {normal:?}: rim");
            assert_eq!(
                mask[idx(axis, 7, 4, 4)],
                0.0,
                "normal {normal:?}: outside rim"
            );

            // add_mask_into must obey the same confinement.
            let mut added = grid.array_zeros();
            piston.add_mask_into(&grid, &mut added);
            assert_eq!(added, mask, "normal {normal:?}: add_mask_into differs");

            // get_source_term must vanish off-plane at a time when the
            // signal amplitude is 1.
            let driven = PistonBuilder::new()
                .center(centre)
                .diameter(4.0e-3)
                .normal(normal)
                .build(Arc::new(SineWave::new(1.0e6, 1.0, 0.0)));
            let t = 2.5e-7; // quarter period: sin(2πft) = 1
            let (cx, cy, cz) = centre;
            let off_plane = match axis {
                0 => (cx + 3.0e-3, cy, cz),
                1 => (cx, cy + 3.0e-3, cz),
                _ => (cx, cy, cz + 3.0e-3),
            };
            assert_eq!(
                driven.get_source_term(t, off_plane.0, off_plane.1, off_plane.2, &grid),
                0.0,
                "normal {normal:?}: source term leaks off-plane"
            );
            assert_eq!(
                driven.get_source_term(t, cx, cy, cz, &grid),
                1.0,
                "normal {normal:?}: source term at centre"
            );
        }
    }

    #[test]
    fn position_visitor_matches_owned_positions() {
        let source = PistonSource::new(PistonConfig::default(), Arc::new(NullSignal));
        let mut visited = Vec::new();
        source.for_each_position(&mut |position| visited.push(position));
        assert_eq!(visited, source.positions());
        assert_eq!(visited, vec![(0.0, 0.0, 0.0)]);
    }

    #[test]
    fn oblique_piston_uses_true_disc_radius_and_projected_cell_width() {
        let grid = Grid::new(11, 9, 11, 0.8e-3, 1.0e-3, 0.8e-3).unwrap();
        let center = (4.0e-3, 4.0e-3, 4.0e-3);
        for normal in [(1.0, 0.0, 1.0), (-1.0, 0.0, -1.0), (2.0, 0.0, 2.0)] {
            let piston = PistonBuilder::new()
                .center(center)
                .diameter(4.0e-3)
                .normal(normal)
                .build(Arc::new(NullSignal));
            let mask = piston.create_mask(&grid);
            assert_eq!(mask[[5, 4, 5]], 1.0);
            // Both points are on the oblique plane. Their physical radii
            // are sqrt(2)*0.8 mm and sqrt(2)*1.6 mm, respectively.
            assert_eq!(mask[[6, 4, 4]], 1.0);
            assert_eq!(mask[[7, 4, 3]], 0.0);
            // Two steps in the normal direction lie outside the slab.
            assert_eq!(mask[[7, 4, 7]], 0.0);
        }

        let grid = Grid::new(9, 9, 9, 1e-3, 1e-3, 2e-3).unwrap();
        let piston = PistonBuilder::new()
            .center((4e-3, 4e-3, 8e-3))
            .diameter(4e-3)
            .normal((1.0, 0.0, 1.0))
            .build(Arc::new(NullSignal));
        let mask = piston.create_mask(&grid);
        // x displacement of 1 mm lies within the projected half-width
        // (1+2)/(2 sqrt(2)) mm, unlike the old x-only slab.
        assert_eq!(mask[[5, 4, 4]], 1.0);
        assert_eq!(mask[[6, 4, 4]], 0.0);
    }

    #[test]
    fn custom_apodization_cannot_extend_piston_support() {
        let grid = Grid::new(9, 9, 9, 1e-3, 1e-3, 1e-3).unwrap();
        let piston = PistonBuilder::new()
            .center((4e-3, 4e-3, 4e-3))
            .diameter(4e-3)
            .apodization(PistonApodization::Custom {
                function: |_, _, _, _, _, _| 0.75,
            })
            .build(Arc::new(NullSignal));
        let mask = piston.create_mask(&grid);
        assert_eq!(mask[[4, 4, 4]], 0.75);
        assert_eq!(mask[[7, 4, 4]], 0.0);
        assert_eq!(mask[[4, 4, 7]], 0.0);
    }

    #[test]
    #[should_panic(expected = "invalid piston normal")]
    fn zero_normal_is_not_silently_replaced() {
        PistonBuilder::new()
            .normal((0.0, 0.0, 0.0))
            .build(Arc::new(NullSignal));
    }

    #[test]
    fn gaussian_piston_sigma_is_in_meters() {
        let grid = Grid::new(6, 2, 2, 1e-3, 1e-3, 1e-3).unwrap();
        for diameter in [4e-3, 8e-3] {
            let mask = PistonBuilder::new()
                .diameter(diameter)
                .apodization(PistonApodization::Gaussian { sigma: 1e-3 })
                .build(Arc::new(NullSignal))
                .create_mask(&grid);
            assert_eq!(mask[[0, 0, 0]], 1.);
            assert!((mask[[1, 0, 0]] - 0.6065306597126334).abs() < 1e-14);
            assert!((mask[[2, 0, 0]] - 0.1353352832366127).abs() < 1e-14);
            assert_eq!(mask[[5, 0, 0]], 0.);
        }
    }
}
