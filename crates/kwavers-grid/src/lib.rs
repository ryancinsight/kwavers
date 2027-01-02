#![doc = include_str!("../README.md")]

pub mod adapter;
pub mod bounds;
pub mod config;
pub mod coordinates;
pub mod error;
pub mod geometry;
// field_ops moved to domain/field/operations.rs
use aequitas::systems::si::quantities::Length;
use eunomia::FloatElement;
use gaia_cartesian::{
    sample_coordinate, uniform_displacement, AxisSpacing, GridAxisError, UniformGrid, WorldPosition,
};
use kwavers_math::fft::kspace;
pub mod operators;
pub mod simple_config;
pub mod stability;
pub mod structure;
pub mod topology;
pub mod validation;
use kwavers_math::fft::spectral as fft_spectral;

// ============================================================================
// EXPLICIT RE-EXPORTS (Grid API)
// ============================================================================

/// Core grid structure and dimensional types
pub use structure::{Bounds, Grid, GridDimension};

/// Grid configuration types
pub use config::{DomainGridParameters, GridType};
pub use simple_config::GridConfig;

/// Coordinate systems
pub use coordinates::{sample_index, CoordinateSystem};

/// Topology definitions
pub use topology::{CartesianTopology, CylindricalTopology, GridTopology, TopologyDimension};

/// Grid adapter and extension traits
pub use adapter::{GridAdapter, GridTopologyExt};

/// Grid validation
pub use validation::GridValidator;

/// FFT utilities for k-space operations
pub use fft_spectral::{fft_shift_2d, get_optimal_fft_size, ifft_shift_2d, is_optimal_fft_size};
pub use kspace::KSpaceCalculator;

/// Geometric-domain primitives
pub use geometry::{
    GeometricDomain, GeometryDimension, GeometryError, PointLocation, RectangularDomain,
    SphericalDomain,
};

pub type Grid3D = Grid;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridDimensions {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
}

impl GridDimensions {
    /// New.
    /// # Panics
    /// - Panics if assertion fails: `Grid dimensions must be non-zero`.
    ///
    #[must_use]
    pub fn new(nx: usize, ny: usize, nz: usize, dx: f64, dy: f64, dz: f64) -> Self {
        assert!(
            nx > 0 && ny > 0 && nz > 0,
            "Grid dimensions must be non-zero"
        );
        assert!(
            dx.is_finite() && dy.is_finite() && dz.is_finite() && dx > 0.0 && dy > 0.0 && dz > 0.0,
            "Grid spacing must be finite and positive"
        );
        Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
        }
    }

    #[must_use]
    pub fn from_grid(grid: &Grid) -> Self {
        Self {
            nx: grid.nx,
            ny: grid.ny,
            nz: grid.nz,
            dx: grid.dx,
            dy: grid.dy,
            dz: grid.dz,
        }
    }

    /// Physical extents `(nx·dx, ny·dy, nz·dz)` in metres.
    #[inline]
    #[must_use]
    pub fn physical_size(&self) -> (f64, f64, f64) {
        let [x, y, z] = self.physical_size_typed();
        (*x.as_base(), *y.as_base(), *z.as_base())
    }

    /// Physical extents with one grid interval per sample, in x, y, z order.
    #[inline]
    #[must_use]
    pub fn physical_size_typed(&self) -> [Length<f64>; 3] {
        let counts = [self.nx, self.ny, self.nz];
        let spacings = [self.dx, self.dy, self.dz].map(Length::from_base);
        core::array::from_fn(|axis| uniform_displacement(counts[axis] as f64, spacings[axis]))
    }

    /// Physical centre of the grid extents `(lx/2, ly/2, lz/2)` in metres.
    ///
    /// This is intentionally origin-free: [`GridDimensions`] carries extents
    /// only. Use [`Grid::center`] for the origin-anchored grid centre.
    #[inline]
    #[must_use]
    pub fn center(&self) -> (f64, f64, f64) {
        let (lx, ly, lz) = self.physical_size();
        (lx / 2.0, ly / 2.0, lz / 2.0)
    }
}

// Extension methods for Grid
impl Grid {
    /// Get minimum spacing
    #[inline]
    #[must_use]
    pub fn min_spacing(&self) -> f64 {
        self.dx.min(self.dy).min(self.dz)
    }

    /// Get maximum spacing
    #[inline]
    #[must_use]
    pub fn max_spacing(&self) -> f64 {
        self.dx.max(self.dy).max(self.dz)
    }

    /// Get physical dimensions of the domain
    #[inline]
    pub fn physical_size(&self) -> (f64, f64, f64) {
        GridDimensions::from_grid(self).physical_size()
    }

    /// Physical extents with one grid interval per sample, in x, y, z order.
    #[inline]
    #[must_use]
    pub fn physical_size_typed(&self) -> [Length<f64>; 3] {
        GridDimensions::from_grid(self).physical_size_typed()
    }

    /// Physical spacing in x, y, z order.
    #[inline]
    #[must_use]
    pub fn spacing_typed(&self) -> [Length<f64>; 3] {
        [self.dx, self.dy, self.dz].map(Length::from_base)
    }

    /// Get grid volume
    #[inline]
    #[must_use]
    pub fn volume(&self) -> f64 {
        let (lx, ly, lz) = self.physical_size();
        lx * ly * lz
    }

    /// Get cell volume
    #[inline]
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.dx * self.dy * self.dz
    }

    /// Check if a point is inside the grid
    #[inline]
    pub fn contains_point(&self, x: f64, y: f64, z: f64) -> bool {
        let (lx, ly, lz) = self.physical_size();
        let [ox, oy, oz] = self.origin;
        x >= ox && x <= ox + lx && y >= oy && y <= oy + ly && z >= oz && z <= oz + lz
    }

    /// Get the bounds of the grid
    #[inline]
    pub fn bounds(&self) -> Bounds {
        let (lx, ly, lz) = self.physical_size();
        let [ox, oy, oz] = self.origin;
        Bounds::new([ox, oy, oz], [ox + lx, oy + ly, oz + lz])
    }

    /// Locate a cell in the origin-anchored local domain, including its upper face.
    ///
    /// Local coordinates are measured in metres relative to the grid origin.
    /// The upper face maps to the last cell, so every returned index can
    /// address a grid field.
    #[inline]
    pub fn coordinates_to_indices(&self, x: f64, y: f64, z: f64) -> Option<(usize, usize, usize)> {
        let geometry = self.prepare_local_cell_lookup().ok()?;
        let [i, j, k] = geometry.locate_including_upper([x, y, z].map(WorldPosition::from_base))?;
        Some((i, j, k))
    }

    /// Prepare origin-anchored Cartesian geometry for repeated local cell queries.
    ///
    /// Rebuild the geometry after changing dimensions, spacing, or origin. Use
    /// [`UniformGrid::locate_including_upper`] to include the outer face.
    ///
    /// # Errors
    ///
    /// Returns the first invalid or unrepresentable axis in x, y, z order.
    #[inline]
    pub fn prepare_local_cell_lookup(&self) -> Result<UniformGrid<3>, GridAxisError> {
        UniformGrid::try_new(
            [self.nx, self.ny, self.nz],
            self.origin.map(WorldPosition::from_base),
            [self.dx, self.dy, self.dz].map(AxisSpacing::from_base),
        )
    }

    /// Compute the x-axis wave-number vector.
    #[inline]
    pub fn compute_kx(&self) -> leto::Array1<f64> {
        KSpaceCalculator::generate_k_vector(self.nx, self.dx)
    }

    /// Compute the y-axis wave-number vector.
    #[inline]
    pub fn compute_ky(&self) -> leto::Array1<f64> {
        KSpaceCalculator::generate_k_vector(self.ny, self.dy)
    }

    /// Compute the z-axis wave-number vector.
    #[inline]
    pub fn compute_kz(&self) -> leto::Array1<f64> {
        KSpaceCalculator::generate_k_vector(self.nz, self.dz)
    }

    /// Calculate CFL timestep for given sound speed
    ///
    /// Uses FDTD stability condition with safety factor
    #[inline]
    #[must_use]
    pub fn cfl_timestep(&self, max_sound_speed: f64) -> f64 {
        stability::StabilityCalculator::cfl_timestep_fdtd(self, max_sound_speed)
    }

    /// Get x coordinates (compatibility)
    #[inline]
    pub fn x_coordinates(&self) -> leto::Array1<f64> {
        CoordinateSystem::generate_x_vector(self)
    }

    /// Get y coordinates (compatibility)
    #[inline]
    pub fn y_coordinates(&self) -> leto::Array1<f64> {
        CoordinateSystem::generate_y_vector(self)
    }

    /// Get z coordinates (compatibility)
    #[inline]
    pub fn z_coordinates(&self) -> leto::Array1<f64> {
        CoordinateSystem::generate_z_vector(self)
    }

    /// Get maximum wavenumber supported by grid
    #[inline]
    pub fn k_max(&self) -> f64 {
        self.k_max
    }

    /// Local x-coordinate of grid index `i` in metres, measured from grid origin.
    #[inline(always)]
    pub fn x(&self, i: usize) -> f64 {
        sample_coordinate(
            f64::from_count(i),
            WorldPosition::from_base(self.origin[0]),
            AxisSpacing::from_base(self.dx),
        )
        .base()
    }

    /// Local y-coordinate of grid index `j` in metres, measured from grid origin.
    #[inline(always)]
    pub fn y(&self, j: usize) -> f64 {
        sample_coordinate(
            f64::from_count(j),
            WorldPosition::from_base(self.origin[1]),
            AxisSpacing::from_base(self.dy),
        )
        .base()
    }

    /// Local z-coordinate of grid index `k` in metres, measured from grid origin.
    #[inline(always)]
    pub fn z(&self, k: usize) -> f64 {
        sample_coordinate(
            f64::from_count(k),
            WorldPosition::from_base(self.origin[2]),
            AxisSpacing::from_base(self.dz),
        )
        .base()
    }

    /// Local (x, y, z) coordinates of grid point `(i, j, k)` in metres.
    #[inline(always)]
    pub fn coords(&self, i: usize, j: usize, k: usize) -> (f64, f64, f64) {
        (self.x(i), self.y(j), self.z(k))
    }

    /// Create a zero-filled 3-D array shaped `[nx, ny, nz]` for this grid.
    ///
    /// Replaces the repeated `Array3::zeros([grid.nx, grid.ny, grid.nz])` idiom.
    #[inline]
    #[must_use]
    pub fn array_zeros(&self) -> leto::Array3<f64> {
        leto::Array3::zeros([self.nx, self.ny, self.nz])
    }

    /// Create a 3-D array shaped `[nx, ny, nz]` filled with `value`.
    ///
    /// Generic over any `Clone` element type — works for `f64`, `bool`,
    /// complex numbers, etc. Replaces the repeated
    /// `Array3::from_elem([grid.nx, grid.ny, grid.nz], v)` idiom.
    #[inline]
    #[must_use]
    pub fn array_fill<T: Clone>(&self, value: T) -> leto::Array3<T> {
        leto::Array3::from_elem([self.nx, self.ny, self.nz], value)
    }

    /// Physical centre of the grid `(x, y, z)` in metres.
    ///
    /// Returns `origin + physical_size() / 2`. Use this instead of scaling
    /// the spacing by the dimension count by hand when sampling medium
    /// properties or sources at the grid centre.
    #[inline]
    #[must_use]
    pub fn center(&self) -> (f64, f64, f64) {
        let (lx, ly, lz) = self.physical_size();
        let [ox, oy, oz] = self.origin;
        (ox + lx / 2.0, oy + ly / 2.0, oz + lz / 2.0)
    }
}
