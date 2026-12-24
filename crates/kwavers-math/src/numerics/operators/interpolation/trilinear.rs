//! Trilinear interpolator for 3D data.
//!
//! ## Mathematical Form
//!
//! For a point (x, y, z) in cell [i,i+1] × [j,j+1] × [k,k+1]:
//!
//! ```text
//! f(x,y,z) = (1-tx)(1-ty)(1-tz) f[i,j,k]
//!          + tx(1-ty)(1-tz) f[i+1,j,k]
//!          + ... (8 terms total)
//! ```
//!
//! ## References
//!
//! - Numerical Recipes, Chapter 3.6

use super::traits::Interpolator;
use kwavers_core::error::{KwaversResult, NumericalError};
use leto::{Array1, Array3, ArrayView1, ArrayView3};

/// Trilinear interpolator (C⁰, order 1, monotonicity-preserving).
#[derive(Debug, Clone)]
pub struct NumericsTrilinearInterpolator {
    dx: f64,
    dy: f64,
    dz: f64,
}

/// Map a physical coordinate onto `(cell_index, local_fraction)` inside `[0, (n - 1) * spacing]`.
///
/// Rejects negative, `NaN`, and infinite coordinates rather than letting
/// `f64::floor() as usize` saturate them to index `0`. Accepts the exact upper
/// endpoint `coord == (n - 1) * spacing` as `(n - 2, 1.0)`.
#[inline]
pub(super) fn validated_cell_index(coord: f64, spacing: f64, n: usize) -> Option<(usize, f64)> {
    if n < 2 || !coord.is_finite() || !spacing.is_finite() || spacing <= 0.0 {
        return None;
    }
    let max_idx = (n - 1) as f64;
    let u = coord / spacing;
    if u < 0.0 || u > max_idx {
        return None;
    }
    if u == max_idx {
        return Some((n - 2, 1.0));
    }
    let i = u.floor() as usize;
    if i >= n - 1 {
        return Some((n - 2, 1.0));
    }
    Some((i, u - i as f64))
}

/// Shared 1D piecewise-linear interpolation kernel.
pub(super) fn interpolate_1d_linear(
    data: ArrayView1<f64>,
    target_points: ArrayView1<f64>,
    dx: f64,
) -> KwaversResult<Array1<f64>> {
    let n = data.shape()[0];
    let max_coord = ((n.saturating_sub(1)) as f64) * dx;
    let mut result = Array1::zeros([target_points.shape()[0]]);

    for (idx, &x) in target_points.iter().enumerate() {
        let Some((i, t)) = validated_cell_index(x, dx, n) else {
            return Err(NumericalError::InterpolationOutOfBounds {
                point: x,
                min: 0.0,
                max: max_coord,
            }
            .into());
        };
        result[idx] = data[i].mul_add(1.0 - t, data[i + 1] * t);
    }

    Ok(result)
}

impl NumericsTrilinearInterpolator {
    /// Create a new trilinear interpolator with grid spacings `dx`, `dy`, `dz` (meters).
    #[must_use]
    pub fn new(dx: f64, dy: f64, dz: f64) -> Self {
        Self { dx, dy, dz }
    }

    /// Interpolate at a single 3D point (x, y, z) in physical coordinates.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn interpolate_point(
        &self,
        data: ArrayView3<f64>,
        x: f64,
        y: f64,
        z: f64,
    ) -> KwaversResult<f64> {
        let [nx, ny, nz] = data.shape();

        let (Some((i, tx)), Some((j, ty)), Some((k, tz))) = (
            validated_cell_index(x, self.dx, nx),
            validated_cell_index(y, self.dy, ny),
            validated_cell_index(z, self.dz, nz),
        ) else {
            return Err(NumericalError::InterpolationOutOfBounds {
                point: z.mul_add(z, y.mul_add(y, x.powi(2))).sqrt(),
                min: 0.0,
                max: ((nx.saturating_sub(1)) as f64 * self.dx)
                    .max((ny.saturating_sub(1)) as f64 * self.dy)
                    .max((nz.saturating_sub(1)) as f64 * self.dz),
            }
            .into());
        };

        let w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz);
        let w100 = tx * (1.0 - ty) * (1.0 - tz);
        let w010 = (1.0 - tx) * ty * (1.0 - tz);
        let w110 = tx * ty * (1.0 - tz);
        let w001 = (1.0 - tx) * (1.0 - ty) * tz;
        let w101 = tx * (1.0 - ty) * tz;
        let w011 = (1.0 - tx) * ty * tz;
        let w111 = tx * ty * tz;

        let value = w111.mul_add(
            data[[i + 1, j + 1, k + 1]],
            w000 * data[[i, j, k]]
                + w100 * data[[i + 1, j, k]]
                + w010 * data[[i, j + 1, k]]
                + w110 * data[[i + 1, j + 1, k]]
                + w001 * data[[i, j, k + 1]]
                + w101 * data[[i + 1, j, k + 1]]
                + w011 * data[[i, j + 1, k + 1]],
        );

        Ok(value)
    }
}

/// Trilinear interpolation at fractional array indices.
///
/// `x`, `y`, `z` are fractional indices into the first, second, and third
/// dimensions of `input`. Out-of-bounds coordinates are clamped to the nearest
/// boundary sample so the function is defined on the closed domain
/// `[0, nx−1] × [0, ny−1] × [0, nz−1]`.
///
/// Used as the single authoritative implementation for all index-space trilinear
/// interpolation in the codebase (resampling kernels, ray-integral attenuation,
/// CT preprocessing). Physical-coordinate callers should use the domain
/// medium trilinear interpolator instead.
#[must_use]
pub fn trilinear_index_space(input: &Array3<f64>, x: f64, y: f64, z: f64) -> f64 {
    let [nx, ny, nz] = input.shape();
    let x0 = x.floor().clamp(0.0, (nx - 1) as f64) as usize;
    let y0 = y.floor().clamp(0.0, (ny - 1) as f64) as usize;
    let z0 = z.floor().clamp(0.0, (nz - 1) as f64) as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = (x - x0 as f64).clamp(0.0, 1.0);
    let ty = (y - y0 as f64).clamp(0.0, 1.0);
    let tz = (z - z0 as f64).clamp(0.0, 1.0);
    let c00 = input[[x0, y0, z0]].mul_add(1.0 - tx, input[[x1, y0, z0]] * tx);
    let c10 = input[[x0, y1, z0]].mul_add(1.0 - tx, input[[x1, y1, z0]] * tx);
    let c01 = input[[x0, y0, z1]].mul_add(1.0 - tx, input[[x1, y0, z1]] * tx);
    let c11 = input[[x0, y1, z1]].mul_add(1.0 - tx, input[[x1, y1, z1]] * tx);
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    c0 * (1.0 - tz) + c1 * tz
}

impl Interpolator for NumericsTrilinearInterpolator {
    fn interpolate_1d(
        &self,
        data: ArrayView1<f64>,
        target_points: ArrayView1<f64>,
    ) -> KwaversResult<Array1<f64>> {
        interpolate_1d_linear(data, target_points, self.dx)
    }

    fn interpolate_3d(
        &self,
        data: ArrayView3<f64>,
        target_x: ArrayView1<f64>,
        target_y: ArrayView1<f64>,
        target_z: ArrayView1<f64>,
    ) -> KwaversResult<Array3<f64>> {
        let nx_target = target_x.shape()[0];
        let ny_target = target_y.shape()[0];
        let nz_target = target_z.shape()[0];

        let mut result = Array3::zeros([nx_target, ny_target, nz_target]);

        for i in 0..nx_target {
            for j in 0..ny_target {
                for k in 0..nz_target {
                    result[[i, j, k]] =
                        self.interpolate_point(data, target_x[i], target_y[j], target_z[k])?;
                }
            }
        }

        Ok(result)
    }

    fn order(&self) -> usize {
        1
    }

    fn is_monotonic(&self) -> bool {
        true
    }
}
