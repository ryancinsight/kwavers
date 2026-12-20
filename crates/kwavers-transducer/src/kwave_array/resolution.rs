//! Advisory for planar BLI sources, evaluated once per rasterization request.

use super::{ElementShape, KWaveArray, KWaveElement};
use crate::transducers::physics::PlanarApertureShape;
use kwavers_grid::Grid;

impl KWaveArray {
    /// Recommended minimum grid intervals across the narrower planar dimension.
    ///
    /// The solver's `rasterized_directivity` test checks a 0.01 absolute error
    /// budget in normalized pressure for grid-centred uniform disks and squares
    /// spanning 0.5, 1 and 2 wavelengths on isotropic 4, 8 and 16 points per
    /// wavelength grids. This is an advisory for aperture sampling only.
    /// Check propagation dispersion, tilted or profiled sources, boundary
    /// clipping and anisotropic grids separately by refinement. BLI integration
    /// samples and stencil cells do not count as extra grid resolution.
    pub const MIN_PLANAR_CELLS: f64 = 8.0;

    /// First planar element below [`Self::MIN_PLANAR_CELLS`], as a zero-based
    /// index and a conservative count of grid intervals. Uses the coarsest
    /// spacing independent of rotation. For sectors, check radial thickness
    /// and arc length at the mean radius. Curved elements are outside scope.
    #[must_use]
    pub fn first_under_resolved_element(&self, grid: &Grid) -> Option<(usize, f64)> {
        let spacing = grid.dx.max(grid.dy).max(grid.dz);
        self.elements.iter().enumerate().find_map(|(i, element)| {
            let width = match element {
                KWaveElement::Shape(ElementShape::ProfiledDisc { diameter, .. }) => *diameter,
                KWaveElement::Shape(_) => return None,
                KWaveElement::PlanarAperture(geometry) => match geometry.shape() {
                    PlanarApertureShape::Disk { radius_m } => 2.0 * radius_m,
                    PlanarApertureShape::Rectangle { width_m, height_m } => width_m.min(height_m),
                    PlanarApertureShape::AnnularSector {
                        inner_radius_m,
                        outer_radius_m,
                        span_angle_rad,
                        ..
                    } => {
                        let arc = 0.5 * (outer_radius_m + inner_radius_m) * span_angle_rad;
                        (outer_radius_m - inner_radius_m).min(arc)
                    }
                },
            };
            let cells = width / spacing;
            (cells < Self::MIN_PLANAR_CELLS).then_some((i, cells))
        })
    }

    pub(super) fn warn_if_under_resolved(&self, grid: &Grid) {
        if !log::log_enabled!(log::Level::Warn) {
            return;
        }
        if let Some((index, cells)) = self.first_under_resolved_element(grid) {
            log::warn!(
                "KWaveArray element {index} may be under-resolved ({cells:.3} grid intervals, \
                 recommend at least {} across width). Check directivity by grid refinement.",
                Self::MIN_PLANAR_CELLS
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singleton_rect_is_centred_and_preserves_area() {
        let grid = Grid::new(32, 32, 32, 0.001, 0.001, 0.001).unwrap();
        let mut array = KWaveArray::new();
        let centre = grid.indices_to_coordinates(16, 16, 16);
        array.add_rect_element(centre, 0.00025, 0.00025).unwrap();
        let weights = array.get_array_weighted_mask(&grid);
        assert_eq!(weights.iter().filter(|&&w| w != 0.0).count(), 1);
        assert!((weights[[16, 16, 16]] - 0.0625).abs() < 1e-12);
    }

    #[test]
    fn resolution_uses_the_narrow_dimension_and_coarsest_spacing() {
        let fine = Grid::new(32, 32, 32, 0.001, 0.001, 0.001).unwrap();
        let coarse = Grid::new(32, 32, 32, 0.001, 0.002, 0.001).unwrap();
        let mut array = KWaveArray::new();
        let centre = (0.016, 0.016, 0.016);
        array.add_disc_element(centre, 0.016, None).unwrap();
        array.add_rect_element(centre, 0.020, 0.008).unwrap();
        assert_eq!(array.first_under_resolved_element(&fine), None);
        assert_eq!(array.first_under_resolved_element(&coarse), Some((1, 4.0)));
        array.add_disc_element(centre, 0.00025, None).unwrap();
        assert_eq!(array.first_under_resolved_element(&fine), Some((2, 0.25)));
        // A sub-cell disk can collapse to a point. Preserve the source while
        // making this loss of aperture observable.
        let mut tiny = KWaveArray::new();
        tiny.add_disc_element(centre, 0.00025, None).unwrap();
        let mask = tiny.get_array_weighted_mask(&fine);
        assert_eq!(mask.iter().filter(|&&w| w != 0.0).count(), 1);
    }
}
