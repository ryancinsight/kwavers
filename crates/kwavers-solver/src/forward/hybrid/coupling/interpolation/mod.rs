//! Interpolation schemes for inter-domain coupling

mod conservative;
mod cubic;
mod linear;

use gaia_cartesian::{sample_coordinate, AxisSpacing, WorldPosition};
use kwavers_core::error::KwaversResult;
use kwavers_grid::sample_index;
use leto::Array3;
use serde::{Deserialize, Serialize};

/// Interpolation schemes for inter-domain coupling
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub enum HybridInterpolationScheme {
    /// Linear interpolation (2nd order)
    Linear,
    /// Keys (1981) cubic convolution, `a = −½` (third order, C¹)
    #[default]
    CubicSpline,
    /// Spectral interpolation (machine precision)
    Spectral,
    /// Conservative interpolation (preserves integrals)
    Conservative,
    /// Adaptive interpolation (switches based on local conditions)
    Adaptive,
}

/// Affine map from physical coordinates to fractional source-array indices.
///
/// Built once per transfer from the bounding box of the source coordinates
/// and the source array shape; shared by every interpolation scheme so that
/// all of them agree on where a target point falls in the source grid.
#[derive(Debug, Clone, Copy)]
pub(super) struct SourceIndexMap {
    origin: [f64; 3],
    spacing: [f64; 3],
    shape: [usize; 3],
}

impl SourceIndexMap {
    /// Map for `shape` samples spanning the bounding box of `coords`.
    pub(super) fn new(coords: &[(f64, f64, f64)], shape: [usize; 3]) -> Self {
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for &(x, y, z) in coords {
            for (axis, value) in [x, y, z].into_iter().enumerate() {
                lo[axis] = lo[axis].min(value);
                hi[axis] = hi[axis].max(value);
            }
        }
        let spacing = std::array::from_fn(|axis| {
            if shape[axis] > 1 {
                (hi[axis] - lo[axis]) / (shape[axis] - 1) as f64
            } else {
                0.0
            }
        });
        Self {
            origin: lo,
            spacing,
            shape,
        }
    }

    /// Fractional index of `point`, clamped to the closed range `[0, n − 1]`
    /// of each axis (a degenerate axis maps to 0).
    pub(super) fn fractional_index(&self, point: (f64, f64, f64)) -> [f64; 3] {
        let p = [point.0, point.1, point.2];
        std::array::from_fn(|axis| {
            let upper = self.shape[axis].saturating_sub(1) as f64;
            if self.spacing[axis] > 0.0 {
                sample_index(p[axis], self.spacing[axis], self.origin[axis]).clamp(0.0, upper)
            } else {
                0.0
            }
        })
    }

    /// Physical coordinate of integer index `index` along `axis`.
    pub(super) fn coordinate(&self, axis: usize, index: usize) -> f64 {
        sample_coordinate(
            index as f64,
            WorldPosition::from_base(self.origin[axis]),
            AxisSpacing::from_base(self.spacing[axis]),
        )
        .base()
    }

    /// Cell measure `Δx·Δy·Δz` of the source samples.
    pub(super) fn cell_volume(&self) -> f64 {
        self.spacing.iter().product()
    }

    /// Write `value` for target number `target` into the source-shaped
    /// `result` (row-major target ordering).
    pub(super) fn store(result: &mut Array3<f64>, target: usize, value: f64) {
        let [nx, ny, nz] = result.shape();
        let (ri, rj, rk) = (target / (ny * nz), (target / nz) % ny, target % nz);
        if ri < nx {
            result[[ri, rj, rk]] = value;
        }
    }
}

/// Manager for interpolation operations
#[derive(Debug)]
pub struct InterpolationManager {
    pub(super) scheme: HybridInterpolationScheme,
}

impl InterpolationManager {
    /// Create a new interpolation manager
    #[must_use]
    pub fn new(scheme: HybridInterpolationScheme) -> Self {
        Self { scheme }
    }

    /// Interpolate fields from source to target grid
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn interpolate(
        &self,
        source_field: &Array3<f64>,
        source_coords: &[(f64, f64, f64)],
        target_coords: &[(f64, f64, f64)],
    ) -> KwaversResult<Array3<f64>> {
        match self.scheme {
            HybridInterpolationScheme::Linear => {
                Self::linear_interpolation(source_field, source_coords, target_coords)
            }
            HybridInterpolationScheme::CubicSpline => {
                Self::cubic_spline_interpolation(source_field, source_coords, target_coords)
            }
            HybridInterpolationScheme::Spectral => {
                Self::spectral_interpolation(source_field, source_coords, target_coords)
            }
            HybridInterpolationScheme::Conservative => {
                Self::conservative_interpolation(source_field, source_coords, target_coords)
            }
            HybridInterpolationScheme::Adaptive => {
                Self::adaptive_interpolation(source_field, source_coords, target_coords)
            }
        }
    }
}
