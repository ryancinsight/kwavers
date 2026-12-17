//! Axis-aligned spatial bounds and their mapping onto a uniform cell lattice.

use crate::coordinates::sample_index;
use std::ops::Range;

/// Distance in cells within which a face snaps to the nearest lattice plane.
///
/// Octree children halve their parent, so their faces lie on cell planes up
/// to round-off; without the snap a face at `7.999_999_999_9` cells would
/// pull in the neighbouring cell.
const LATTICE_PLANE_SNAP_CELLS: f64 = 1e-9;

/// Spatial bounds for a region
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    /// Minimum coordinates [x, y, z]
    pub min: [f64; 3],
    /// Maximum coordinates [x, y, z]
    pub max: [f64; 3],
}

impl Bounds {
    /// Create new bounds
    #[must_use]
    pub fn new(min: [f64; 3], max: [f64; 3]) -> Self {
        Self { min, max }
    }

    /// Get the center point
    #[must_use]
    pub fn center(&self) -> [f64; 3] {
        [
            (self.min[0] + self.max[0]) / 2.0,
            (self.min[1] + self.max[1]) / 2.0,
            (self.min[2] + self.max[2]) / 2.0,
        ]
    }

    /// Per-axis extent `max − min`.
    #[must_use]
    pub fn extent(&self) -> [f64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// Half-open cell-index ranges that `region` covers on a lattice of
    /// `cells[a]` uniform cells spanning `self` on axis `a`.
    ///
    /// Each face maps through [`sample_index`] with spacing
    /// `extent[a] / cells[a]` and origin `self.min[a]`, so the mapping is
    /// relative to *this* (domain) box, never to the region's own width
    /// (kwavers#1405, kwavers#1410). The lower face is floored and the upper
    /// face ceiled, so every cell the region touches is included; faces within
    /// `1e-9` cells of a lattice plane snap to it. Both ends are clamped to
    /// `0..=cells[a]`, so a region outside the domain yields an empty range.
    ///
    /// Returns `None` if this box has a non-positive (or non-finite) extent
    /// on any axis, since no lattice can span it.
    #[must_use]
    pub fn cell_index_ranges(&self, region: &Self, cells: [usize; 3]) -> Option<[Range<usize>; 3]> {
        let extent = self.extent();
        if extent.iter().any(|&e| !(e.is_finite() && e > 0.0)) {
            return None;
        }
        Some(std::array::from_fn(|axis| {
            let count = cells[axis];
            let spacing = extent[axis] / count as f64;
            let face = |position: f64| {
                let index = sample_index(position, spacing, self.min[axis]);
                let plane = index.round();
                let snapped = if (index - plane).abs() < LATTICE_PLANE_SNAP_CELLS {
                    plane
                } else {
                    index
                };
                snapped.clamp(0.0, count as f64)
            };
            // Clamped to [0, count], so the casts cannot truncate or wrap.
            let lo = face(region.min[axis]).floor() as usize;
            let hi = face(region.max[axis]).ceil() as usize;
            lo..hi.max(lo)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::Bounds;

    #[test]
    fn child_ranges_are_relative_to_the_domain_not_the_child_width() {
        // kwavers#1405/#1410: the far half of [0, 1] on 16 cells is 8..16,
        // whereas the node-relative mapping min/width·n gave 16..16 (empty).
        let domain = Bounds::new([0.0; 3], [1.0; 3]);
        let low = Bounds::new([0.0; 3], [0.5; 3]);
        let high = Bounds::new([0.5; 3], [1.0; 3]);
        let cells = [16, 16, 16];
        assert_eq!(
            domain.cell_index_ranges(&low, cells),
            Some([0..8, 0..8, 0..8])
        );
        assert_eq!(
            domain.cell_index_ranges(&high, cells),
            Some([8..16, 8..16, 8..16])
        );
    }

    #[test]
    fn ranges_honour_a_non_zero_origin_and_anisotropic_cells() {
        let domain = Bounds::new([1.0, -2.0, 0.3], [1.1, 2.0, 0.6]);
        let region = Bounds::new([1.05, 0.0, 0.45], [1.1, 1.0, 0.6]);
        assert_eq!(
            domain.cell_index_ranges(&region, [10, 8, 6]),
            Some([5..10, 4..6, 3..6])
        );
    }

    #[test]
    fn partial_cells_are_covered_and_outside_regions_are_empty() {
        let domain = Bounds::new([0.0; 3], [1.0; 3]);
        let region = Bounds::new([0.26, 0.0, 0.9], [0.49, 1.0, 1.5]);
        assert_eq!(
            domain.cell_index_ranges(&region, [4, 4, 4]),
            Some([1..2, 0..4, 3..4])
        );
        let outside = Bounds::new([2.0; 3], [3.0; 3]);
        let ranges = domain.cell_index_ranges(&outside, [4, 4, 4]);
        assert!(ranges.is_some_and(|r| r.iter().all(|axis| axis.is_empty())));
    }

    #[test]
    fn degenerate_domain_has_no_lattice() {
        let flat = Bounds::new([0.0; 3], [1.0, 0.0, 1.0]);
        assert_eq!(flat.cell_index_ranges(&flat, [4, 4, 4]), None);
    }
}
