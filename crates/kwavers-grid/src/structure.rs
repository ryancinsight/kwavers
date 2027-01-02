//! Grid structure and basic operations
//!
//! This module defines the core grid structure for spatial discretization.

pub use super::bounds::Bounds;
use super::coordinates::sample_index;
use super::error::GridError;
use eunomia::FloatElement;
use gaia_cartesian::{sample_coordinate, AxisSpacing, GridAxisError, UniformGrid, WorldPosition};
use leto::Array3;
use log::debug;

/// Epsilon for floating point comparisons of grid spacing (crate SSOT).
pub(crate) const GRID_SPACING_EQUALITY_EPSILON: f64 = 1e-10;

/// GridDimension selector for coordinate generation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridDimension {
    X,
    Y,
    Z,
}

/// Defines a 3D Cartesian grid for the simulation domain.
///
/// ## Not yet implemented
///
/// - **Adaptive mesh refinement (AMR)**: Hierarchical grid with 2:1 refinement ratio
///   constraints to capture bubble collapse compression ratios above 100.
/// - **Wavelet error estimation**: Solution-based refinement indicators.
/// - **Parallel load balancing**: Dynamic work distribution for multi-bubble AMR.
/// - **Grid transfer operators**: Restriction and prolongation for coarse-to-fine
///   interpolation with preserved CFL stability.
#[derive(Debug, Clone)]
pub struct Grid {
    /// Number of points in x-direction
    pub nx: usize,
    /// Number of points in y-direction
    pub ny: usize,
    /// Number of points in z-direction
    pub nz: usize,
    /// Spacing in x-direction (meters)
    pub dx: f64,
    /// Spacing in y-direction (meters)
    pub dy: f64,
    /// Spacing in z-direction (meters)
    pub dz: f64,
    /// Origin of the grid [x0, y0, z0]
    pub origin: [f64; 3],
    /// Dimensionality of the grid (1, 2, or 3)
    pub dimensionality: usize,
    /// Maximum wavenumber supported by the grid
    pub k_max: f64,
}

impl Default for Grid {
    /// Creates a default 32x32x32 grid with 1mm spacing
    fn default() -> Self {
        // Direct construction since we know the values are valid
        let dx = 1e-3;
        let dy = 1e-3;
        let dz = 1e-3;
        let k_max = std::f64::consts::PI / dx;

        Self {
            nx: 32,
            ny: 32,
            nz: 32,
            dx,
            dy,
            dz,
            origin: [0.0, 0.0, 0.0],
            dimensionality: 3,
            k_max,
        }
    }
}

impl Grid {
    /// Creates a new grid with specified dimensions and spacing.
    /// Returns a `GridError` if parameters are invalid.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f64,
        dy: f64,
        dz: f64,
    ) -> Result<Self, GridError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(GridError::ZeroDimension { nx, ny, nz });
        }
        if !(dx.is_finite() && dx > 0.0 && dy.is_finite() && dy > 0.0 && dz.is_finite() && dz > 0.0)
        {
            return Err(GridError::NonPositiveSpacing { dx, dy, dz });
        }

        let mut dimensionality = 0;
        if nx > 1 {
            dimensionality += 1;
        }
        if ny > 1 {
            dimensionality += 1;
        }
        if nz > 1 {
            dimensionality += 1;
        }
        if dimensionality == 0 {
            dimensionality = 1;
        } // Scalar point

        let min_dx = if nx > 1 { dx } else { f64::MAX }
            .min(if ny > 1 { dy } else { f64::MAX })
            .min(if nz > 1 { dz } else { f64::MAX });

        // Handle cases where all dimensions are 1
        let min_dx = if min_dx == f64::MAX { dx } else { min_dx };
        let k_max = std::f64::consts::PI / min_dx;

        let grid = Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            origin: [0.0, 0.0, 0.0],
            dimensionality,
            k_max,
        };

        debug!(
            "Created grid: {}x{}x{} points, spacing: ({:.3e}, {:.3e}, {:.3e}) m",
            nx, ny, nz, dx, dy, dz
        );

        Ok(grid)
    }

    /// Creates a new grid with the same spacing in all directions
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn uniform(n: usize, spacing: f64) -> Result<Self, GridError> {
        Self::new(n, n, n, spacing, spacing, spacing)
    }

    /// Create a grid optimized for a given frequency
    /// Domain-specific factory method following Information Expert
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn create_for_frequency(
        frequency: f64,
        sound_speed: f64,
        points_per_wavelength: usize,
    ) -> Result<Self, GridError> {
        let wavelength = sound_speed / frequency;
        let spacing = wavelength / points_per_wavelength as f64;

        // Calculate reasonable grid size based on wavelength (approx 10 wavelengths)
        let size = ((wavelength * 10.0) / spacing) as usize;
        let size = size.max(16); // Minimum 16 points per dimension

        Self::new(size, size, size, spacing, spacing, spacing)
    }

    /// Get the total number of grid points
    #[must_use]
    #[inline]
    pub fn size(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Return the total number of grid points when the dimensions fit in `usize`.
    ///
    /// Callers that allocate an array indexed by all grid points must use this
    /// checked form at their fallible allocation boundary. `Grid` dimensions are
    /// public for interoperability, so an instance can be externally mutated
    /// after construction.
    #[must_use]
    #[inline]
    pub fn checked_size(&self) -> Option<usize> {
        self.nx.checked_mul(self.ny)?.checked_mul(self.nz)
    }

    /// Get dimensions as a tuple
    #[must_use]
    #[inline]
    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Get spacing as a tuple
    #[must_use]
    #[inline]
    pub fn spacing(&self) -> (f64, f64, f64) {
        (self.dx, self.dy, self.dz)
    }

    /// Get total number of grid points (alias for size)
    #[must_use]
    #[inline]
    pub fn total_grid_points(&self) -> usize {
        self.size()
    }

    /// Check if the grid has uniform spacing
    #[must_use]
    #[inline]
    pub fn is_uniform(&self) -> bool {
        (self.dx - self.dy).abs() < GRID_SPACING_EQUALITY_EPSILON
            && (self.dy - self.dz).abs() < GRID_SPACING_EQUALITY_EPSILON
    }

    /// Convert grid indices to physical coordinates
    #[must_use]
    #[inline]
    pub fn indices_to_coordinates(&self, i: usize, j: usize, k: usize) -> (f64, f64, f64) {
        (
            sample_coordinate(
                f64::from_count(i),
                WorldPosition::from_base(self.origin[0]),
                AxisSpacing::from_base(self.dx),
            )
            .base(),
            sample_coordinate(
                f64::from_count(j),
                WorldPosition::from_base(self.origin[1]),
                AxisSpacing::from_base(self.dy),
            )
            .base(),
            sample_coordinate(
                f64::from_count(k),
                WorldPosition::from_base(self.origin[2]),
                AxisSpacing::from_base(self.dz),
            )
            .base(),
        )
    }

    /// Continuous (fractional) sample index of a physical position, per axis.
    ///
    /// The inverse of [`Self::indices_to_coordinates`]:
    /// `index[a] = (position[a] − origin[a]) / spacing[a]`, without rounding
    /// or clipping. Interpolators and nearest-sample lookups must use this
    /// (or [`Self::position_to_indices`]) rather than `position / spacing`,
    /// which ignores a nonzero origin (kwavers#1729).
    #[must_use]
    #[inline]
    pub fn continuous_index(&self, position: [f64; 3]) -> [f64; 3] {
        [
            sample_index(position[0], self.dx, self.origin[0]),
            sample_index(position[1], self.dy, self.origin[1]),
            sample_index(position[2], self.dz, self.origin[2]),
        ]
    }

    /// Get an iterator over the coordinates for a specific dimension.
    /// This returns a statically-dispatched iterator with no heap allocation.
    pub fn coordinates(&self, dim: GridDimension) -> impl Iterator<Item = f64> + '_ {
        let (count, spacing, origin) = match dim {
            GridDimension::X => (self.nx, self.dx, self.origin[0]),
            GridDimension::Y => (self.ny, self.dy, self.origin[1]),
            GridDimension::Z => (self.nz, self.dz, self.origin[2]),
        };
        (0..count).map(move |i| {
            sample_coordinate(
                f64::from_count(i),
                WorldPosition::from_base(origin),
                AxisSpacing::from_base(spacing),
            )
            .base()
        })
    }

    /// Locate the cell containing a physical position relative to the grid origin.
    ///
    /// The upper face of the domain belongs to the last cell. For an
    /// upper-exclusive lookup, use [`crate::CoordinateSystem::position_to_indices`].
    /// A nonfinite position or a grid with an unrepresentable axis has no cell.
    /// The exact rounded interior face belongs to the higher-index cell.
    #[must_use]
    #[inline]
    pub fn position_to_indices(&self, x: f64, y: f64, z: f64) -> Option<(usize, usize, usize)> {
        self.locate_cell::<true>([x, y, z])
    }

    /// Prepare a snapshot of the grid geometry for repeated cell lookups.
    ///
    /// Coordinates are in meters in x, y, z order. Prepare a new snapshot if
    /// the grid origin, dimensions or spacing change.
    ///
    /// # Errors
    ///
    /// Returns the first invalid or unrepresentable axis in x, y, z order.
    #[inline]
    pub fn prepare_cell_lookup(&self) -> Result<UniformGrid<3>, GridAxisError> {
        UniformGrid::try_new(
            [self.nx, self.ny, self.nz],
            self.origin.map(WorldPosition::from_base),
            [self.dx, self.dy, self.dz].map(AxisSpacing::from_base),
        )
    }

    #[inline]
    pub(crate) fn locate_cell<const INCLUDE_UPPER_FACE: bool>(
        &self,
        position: [f64; 3],
    ) -> Option<(usize, usize, usize)> {
        let geometry = self.prepare_cell_lookup().ok()?;
        let position = position.map(WorldPosition::from_base);
        let [i, j, k] = if INCLUDE_UPPER_FACE {
            geometry.locate_including_upper(position)?
        } else {
            geometry.locate(position)?
        };
        Some((i, j, k))
    }

    #[inline]
    pub(crate) fn contains_position(&self, position: [f64; 3]) -> bool {
        self.prepare_cell_lookup()
            .is_ok_and(|geometry| geometry.contains(position.map(WorldPosition::from_base)))
    }

    /// Create a zero-initialized field with grid dimensions
    #[inline]
    pub fn create_field(&self) -> Array3<f64> {
        Array3::zeros([self.nx, self.ny, self.nz])
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid, GridDimension};
    use crate::error::GridError;

    #[test]
    fn continuous_index_inverts_origin_aware_coordinates() {
        let mut grid = Grid::new(4, 5, 6, 0.2, 0.3, 0.4).unwrap();
        grid.origin = [1.0, -2.0, 0.5];
        let (x, y, z) = grid.indices_to_coordinates(3, 2, 5);
        let index = grid.continuous_index([x, y, z]);
        for (got, want) in index.into_iter().zip([3.0, 2.0, 5.0]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        assert_eq!(
            grid.continuous_index([1.1, -2.0, 0.5])[0],
            (1.1 - 1.0) / 0.2
        );
    }

    #[test]
    fn coordinate_accessors_use_grid_origin() {
        let mut grid = Grid::new(4, 5, 6, 0.2, 0.3, 0.4).unwrap();
        grid.origin = [1.0, -2.0, 0.5];

        let coordinates = grid.indices_to_coordinates(2, 3, 4);
        assert_close(coordinates.0, 1.4);
        assert_close(coordinates.1, -1.1);
        assert_close(coordinates.2, 2.1);

        assert_sequence_close(
            &grid.coordinates(GridDimension::X).collect::<Vec<_>>(),
            &[1.0, 1.2, 1.4, 1.6],
        );
        assert_sequence_close(
            &grid.coordinates(GridDimension::Y).collect::<Vec<_>>(),
            &[-2.0, -1.7, -1.4, -1.1, -0.8],
        );
    }

    #[test]
    fn position_to_indices_is_origin_relative() {
        let mut grid = Grid::new(4, 5, 6, 0.2, 0.3, 0.4).unwrap();
        grid.origin = [1.0, -2.0, 0.5];

        assert_eq!(grid.position_to_indices(1.0, -2.0, 0.5), Some((0, 0, 0)));
        assert_eq!(grid.position_to_indices(1.41, -1.09, 2.11), Some((2, 3, 4)));
        assert_eq!(grid.position_to_indices(0.99, -2.0, 0.5), None);
        assert_eq!(grid.position_to_indices(1.0, -2.31, 0.5), None);
    }

    #[test]
    fn point_accessors_bounds_and_center_honor_grid_origin() {
        // Regression test for #1649: every physical accessor must measure
        // from the grid origin, not from zero.
        let mut grid = Grid::new(4, 5, 6, 0.2, 0.3, 0.4).unwrap();
        grid.origin = [1.0, -2.0, 0.5];

        assert_close(grid.x(0), 1.0);
        assert_close(grid.x(3), 1.6);
        assert_close(grid.y(0), -2.0);
        assert_close(grid.y(4), -0.8);
        assert_close(grid.z(0), 0.5);
        assert_close(grid.z(5), 2.5);
        assert_eq!(grid.coords(2, 3, 4), grid.indices_to_coordinates(2, 3, 4));

        let bounds = grid.bounds();
        assert_eq!(bounds.min, [1.0, -2.0, 0.5]);
        assert_close(bounds.max[0], 1.8);
        assert_close(bounds.max[1], -0.5);
        assert_close(bounds.max[2], 2.9);

        assert!(grid.contains_point(1.0, -2.0, 0.5));
        assert!(grid.contains_point(1.8, -0.5, 2.9));
        // Zero-based coordinates from before the fix lie outside the grid.
        assert!(!grid.contains_point(0.2, 0.3, 0.4));

        let center = grid.center();
        assert_close(center.0, 1.4);
        assert_close(center.1, -1.25);
        assert_close(center.2, 1.7);
    }

    #[test]
    fn local_cell_lookup_returns_addressable_indices_on_outer_faces() {
        let mut grid = Grid::new(4, 2, 1, 0.25, 0.5, 0.125).expect("valid grid");
        grid.origin = [20.0, -7.5, 1.25];

        // Anchored domain: x in [20, 21], y in [-7.5, -6.5], z in [1.25, 1.375].
        // The including-upper lookup agrees with the origin-relative lookup on
        // every interior point now; both used to disagree (see #1649).
        assert_eq!(
            grid.coordinates_to_indices(21.0, -6.5, 1.375),
            Some((3, 1, 0))
        );
        assert_eq!(
            grid.coordinates_to_indices(20.25, -7.0, 1.25),
            Some((1, 1, 0))
        );
        assert_eq!(
            grid.coordinates_to_indices(21.0_f64.next_up(), -6.5, 1.375),
            None
        );
        assert_eq!(
            grid.coordinates_to_indices(20.25, -7.0, 1.25),
            grid.position_to_indices(20.25, -7.0, 1.25)
        );
        assert_eq!(grid.position_to_indices(20.25, -7.0, 1.25), Some((1, 1, 0)));
    }

    #[test]
    fn checked_size_rejects_unaddressable_dimensions() {
        let grid =
            Grid::new(usize::MAX, 2, 1, 1.0, 1.0, 1.0).expect("individual dimensions remain valid");
        assert_eq!(grid.checked_size(), None);
    }

    #[test]
    fn grid_rejects_non_finite_spacing() {
        for spacing in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = Grid::new(1, 1, 1, spacing, 1.0, 1.0)
                .expect_err("grid spacing must be finite and positive");
            match error {
                GridError::NonPositiveSpacing { dx, dy, dz } => {
                    if spacing.is_nan() {
                        assert!(dx.is_nan());
                    } else {
                        assert_eq!(dx, spacing);
                    }
                    assert_eq!(dy, 1.0);
                    assert_eq!(dz, 1.0);
                }
                other => panic!("expected spacing validation error, got {other:?}"),
            }
        }
    }

    fn assert_sequence_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert_close(actual, expected);
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        let tolerance = 64.0 * f64::EPSILON * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }
}
