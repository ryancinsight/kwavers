//! CBS grid and bandlimited point projection.

use aequitas::systems::si::quantities::Length;
use aequitas::systems::si::units::Meter;
use gaia_cartesian::{
    centered_sample_index, centered_sample_position, nearest_sample_index_clamped,
    uniform_displacement,
};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::sinc;
use kwavers_transducer::transducers::ElementPosition;
use std::f64::consts::PI;

/// Default BLI tolerance used by the canonical k-Wave-compatible source path.
pub const DEFAULT_BLI_TOLERANCE: f64 = 0.05;

/// Uniform Cartesian volume grid for CBS kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridSpec {
    pub dimensions: (usize, usize, usize),
    pub spacing_m: f64,
}

impl GridSpec {
    /// Create a centered uniform grid spec.
    ///
    /// # Errors
    /// Returns an error if dimensions or spacing are invalid.
    pub fn new(dimensions: (usize, usize, usize), spacing_m: f64) -> KwaversResult<Self> {
        let (nx, ny, nz) = dimensions;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(KwaversError::InvalidInput(format!(
                "CBS grid dimensions must be nonzero, got {dimensions:?}"
            )));
        }
        if !spacing_m.is_finite() || spacing_m <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "CBS grid spacing must be positive and finite, got {spacing_m}"
            )));
        }
        Ok(Self {
            dimensions,
            spacing_m,
        })
    }

    #[must_use]
    pub fn len(self) -> usize {
        let (nx, ny, nz) = self.dimensions;
        nx * ny * nz
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn cell_volume_m3(self) -> f64 {
        self.spacing_m.powi(3)
    }

    #[must_use]
    pub fn linear_index(self, ix: usize, iy: usize, iz: usize) -> usize {
        let (_, ny, nz) = self.dimensions;
        ix * ny * nz + iy * nz + iz
    }

    #[must_use]
    pub fn center_at(self, ix: usize, iy: usize, iz: usize) -> ElementPosition {
        let (nx, ny, nz) = self.dimensions;
        let spacing = Length::from_base(self.spacing_m);
        ElementPosition {
            x: centered_sample_position(nx, ix as f64, spacing),
            y: centered_sample_position(ny, iy as f64, spacing),
            z: centered_sample_position(nz, iz as f64, spacing),
        }
    }

    #[must_use]
    pub fn centers(self) -> Vec<(usize, ElementPosition)> {
        let (nx, ny, nz) = self.dimensions;
        let mut centers = Vec::with_capacity(self.len());
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    centers.push((self.linear_index(ix, iy, iz), self.center_at(ix, iy, iz)));
                }
            }
        }
        centers
    }

    #[must_use]
    pub fn min_distance_m(self) -> f64 {
        0.5 * self.spacing_m
    }
}

/// BLI projection configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BliConfig {
    pub tolerance: f64,
}

impl Default for BliConfig {
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_BLI_TOLERANCE,
        }
    }
}

impl BliConfig {
    /// Stencil half-width in grid cells.
    ///
    /// # Errors
    /// Returns an error if tolerance is invalid.
    pub fn half_width(self) -> KwaversResult<isize> {
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "BLI tolerance must be positive and finite, got {}",
                self.tolerance
            )));
        }
        Ok((1.0 / (PI * self.tolerance)).ceil() as isize)
    }
}

/// Weighted grid contribution for point injection or recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridWeight {
    pub linear_index: usize,
    pub weight: f64,
}

/// Compute BLI weights for a point, rejecting empty support with a typed error.
///
/// Shared by every projection site so gather and scatter use one stencil
/// definition and the adjoint is the transpose by construction.
///
/// # Errors
/// Returns an error when the point has no BLI support on the grid.
pub fn nonempty_bli_weights(
    grid: GridSpec,
    point: ElementPosition,
    role: &str,
) -> KwaversResult<Vec<GridWeight>> {
    let weights = bli_weights(grid, point, BliConfig::default())?;
    if weights.is_empty() {
        return Err(KwaversError::InvalidInput(format!(
            "CBS {role} point {:?} lies outside the inversion grid {:?} with spacing {}",
            point, grid.dimensions, grid.spacing_m
        )));
    }
    Ok(weights)
}

/// Compute BLI weights for a continuous point on a centered grid.
///
/// # Errors
/// Returns an error if the grid/config are invalid.
pub fn bli_weights(
    grid: GridSpec,
    point: ElementPosition,
    config: BliConfig,
) -> KwaversResult<Vec<GridWeight>> {
    let half_width = config.half_width()?;
    if !within_stencil_support(grid, point, half_width) {
        return Ok(Vec::new());
    }
    let (nx, ny, nz) = grid.dimensions;
    let nearest = nearest_indices(grid, point);
    let on_grid = on_grid_axes(grid, point, nearest);
    let mut weights = Vec::new();

    for di in -half_width..=half_width {
        if on_grid[0] && di != 0 {
            continue;
        }
        for dj in -half_width..=half_width {
            if on_grid[1] && dj != 0 {
                continue;
            }
            for dk in -half_width..=half_width {
                if on_grid[2] && dk != 0 {
                    continue;
                }
                let ix = nearest[0] as isize + di;
                let iy = nearest[1] as isize + dj;
                let iz = nearest[2] as isize + dk;
                if ix < 0
                    || iy < 0
                    || iz < 0
                    || ix >= nx as isize
                    || iy >= ny as isize
                    || iz >= nz as isize
                {
                    continue;
                }
                let ix = ix as usize;
                let iy = iy as usize;
                let iz = iz as usize;
                let center = grid.center_at(ix, iy, iz);
                let weight = sinc(
                    PI * (center.x.in_unit::<Meter>() - point.x.in_unit::<Meter>())
                        / grid.spacing_m,
                ) * sinc(
                    PI * (center.y.in_unit::<Meter>() - point.y.in_unit::<Meter>())
                        / grid.spacing_m,
                ) * sinc(
                    PI * (center.z.in_unit::<Meter>() - point.z.in_unit::<Meter>())
                        / grid.spacing_m,
                );
                if weight != 0.0 {
                    weights.push(GridWeight {
                        linear_index: grid.linear_index(ix, iy, iz),
                        weight,
                    });
                }
            }
        }
    }
    Ok(weights)
}

fn nearest_indices(grid: GridSpec, point: ElementPosition) -> [usize; 3] {
    let (nx, ny, nz) = grid.dimensions;
    [
        nearest_axis(nx, grid.spacing_m, point.x.in_unit::<Meter>()),
        nearest_axis(ny, grid.spacing_m, point.y.in_unit::<Meter>()),
        nearest_axis(nz, grid.spacing_m, point.z.in_unit::<Meter>()),
    ]
}

fn within_stencil_support(grid: GridSpec, point: ElementPosition, half_width: isize) -> bool {
    let (nx, ny, nz) = grid.dimensions;
    axis_within_support(nx, grid.spacing_m, point.x.in_unit::<Meter>(), half_width)
        && axis_within_support(ny, grid.spacing_m, point.y.in_unit::<Meter>(), half_width)
        && axis_within_support(nz, grid.spacing_m, point.z.in_unit::<Meter>(), half_width)
}

fn axis_within_support(n: usize, spacing_m: f64, value_m: f64, half_width: isize) -> bool {
    let spacing = Length::from_base(spacing_m);
    let min_center = *centered_sample_position(n, 0.0, spacing).as_base();
    let max_center = *centered_sample_position(n, (n - 1) as f64, spacing).as_base();
    let support = *uniform_displacement(half_width as f64, spacing).as_base();
    value_m >= min_center - support && value_m <= max_center + support
}

fn nearest_axis(n: usize, spacing_m: f64, value_m: f64) -> usize {
    let index = centered_sample_index(n, Length::from_base(value_m), Length::from_base(spacing_m));
    nearest_sample_index_clamped(n, index).unwrap_or(0)
}

fn on_grid_axes(grid: GridSpec, point: ElementPosition, nearest: [usize; 3]) -> [bool; 3] {
    let center = grid.center_at(nearest[0], nearest[1], nearest[2]);
    let threshold = grid.spacing_m * 1.0e-3;
    [
        (center.x.in_unit::<Meter>() - point.x.in_unit::<Meter>()).abs() < threshold,
        (center.y.in_unit::<Meter>() - point.y.in_unit::<Meter>()).abs() < threshold,
        (center.z.in_unit::<Meter>() - point.z.in_unit::<Meter>()).abs() < threshold,
    ]
}
