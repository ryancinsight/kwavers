//! Piston source implementation
//!
//! This source models a planar piston transducer that generates
//! acoustic waves from a flat surface.
//!
//! The source's spatial support is the piston disc: points within the
//! radius of the center, confined axially to the one-grid-cell-thick slab
//! `|(p − c) · n̂| ≤ Δ/2` in the plane through the center perpendicular to
//! the normal (Δ = grid spacing along the normal's dominant axis). This is
//! the same bounded-plane support the `TransducerArray2D` source uses; the
//! mask does not extend along the axis beyond that single slab.

use kwavers_grid::Grid;
use kwavers_signal::Signal;
use kwavers_source::{Source, SourceField};
use leto::Array3;
use std::f64::consts::PI;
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
    /// Gaussian apodization
    Gaussian { sigma: f64 },
    /// Raised-cosine taper from unity at the centre to zero at the rim.
    Cosine,
    /// Custom apodization function
    ///
    /// The function receives `(x, y, z, cx, cy, cz)` (evaluation point and
    /// piston center, in meters) and its return value is used unmodified:
    /// unlike the built-in apodizations it is *not* windowed by the piston
    /// disc or by the one-cell axial slab. The function alone defines the
    /// source's spatial support, including its extent along the piston axis.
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
}

impl PistonSource {
    /// Create a new piston source
    pub fn new(config: PistonConfig, signal: Arc<dyn Signal>) -> Self {
        let radius = config.diameter / 2.0;
        Self {
            config,
            signal,
            radius,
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

        // Project onto the piston plane (perpendicular to normal), and take
        // the grid spacing along the normal's dominant axis as the axial
        // slab thickness Δ.
        let (radial_distance, axial_thickness) = match self.config.normal {
            (nx, _ny, _nz) if nx.abs() > 0.5 => {
                // Piston is mainly in y-z plane
                (dy.hypot(dz), grid.dx)
            }
            (_nx, ny, _nz) if ny.abs() > 0.5 => {
                // Piston is mainly in x-z plane
                (dx.hypot(dz), grid.dy)
            }
            _ => {
                // Piston is mainly in x-y plane (default)
                (dx.hypot(dy), grid.dz)
            }
        };

        // Axial offset from the piston plane, (p − c) · n̂. The built-in
        // apodizations are confined to |(p − c) · n̂| ≤ Δ/2; without this
        // confinement the mask is an infinite cylinder along the axis.
        let (nx, ny, nz) = self.config.normal;
        let normal_len = (nx * nx + ny * ny + nz * nz).sqrt();
        let axial_offset = if normal_len > 0.0 {
            (dx * nx + dy * ny + dz * nz) / normal_len
        } else {
            dz
        };
        let in_axial_slab = axial_offset.abs() <= axial_thickness / 2.0;

        match self.config.apodization {
            PistonApodization::Uniform => {
                if in_axial_slab && radial_distance <= self.radius {
                    1.0
                } else {
                    0.0
                }
            }
            PistonApodization::Gaussian { sigma } => {
                if in_axial_slab && radial_distance <= self.radius {
                    (-radial_distance.powi(2) / (2.0 * sigma.powi(2))).exp()
                } else {
                    0.0
                }
            }
            PistonApodization::Cosine => {
                if in_axial_slab && radial_distance < self.radius {
                    0.5 * (1.0 + (PI * (radial_distance / self.radius)).cos())
                } else {
                    0.0
                }
            }
            // Custom functions define their own spatial support, including
            // the axial extent (see the variant documentation); the built-in
            // disc/slab windowing is not applied on top of them.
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
}
