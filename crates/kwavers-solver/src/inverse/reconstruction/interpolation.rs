//! 3D interpolation utilities for reconstruction

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::Array3;

use super::config::{InterpolationKernel, ReconstructionInterpolationMethod};

/// Interpolate value at arbitrary world position.
///
/// The position is mapped to a fractional sample index through the
/// origin-aware [`Grid::continuous_index`], then clamped to the grid.
///
/// # Errors
/// - Returns `KwaversError::FeatureNotAvailable` for
///   [`ReconstructionInterpolationMethod::Cubic`] and
///   [`ReconstructionInterpolationMethod::Sinc`], which have no kernel yet;
///   they are refused rather than silently run as trilinear (kwavers#1695).
pub fn interpolate_3d(
    field: &Array3<f64>,
    position: [f64; 3],
    grid: &Grid,
    method: &ReconstructionInterpolationMethod,
) -> KwaversResult<f64> {
    let kernel = method.kernel()?;
    let [i, j, k] = grid.continuous_index(position);
    let i = i.clamp(0.0, (grid.nx - 1) as f64);
    let j = j.clamp(0.0, (grid.ny - 1) as f64);
    let k = k.clamp(0.0, (grid.nz - 1) as f64);

    Ok(match kernel {
        InterpolationKernel::Nearest => {
            let i = i.round() as usize;
            let j = j.round() as usize;
            let k = k.round() as usize;
            field[[i.min(grid.nx - 1), j.min(grid.ny - 1), k.min(grid.nz - 1)]]
        }
        InterpolationKernel::Trilinear => trilinear_interpolation(field, i, j, k, grid),
    })
}

/// Trilinear interpolation
fn trilinear_interpolation(field: &Array3<f64>, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
    let i0 = x.floor() as usize;
    let j0 = y.floor() as usize;
    let k0 = z.floor() as usize;

    let i1 = (i0 + 1).min(grid.nx - 1);
    let j1 = (j0 + 1).min(grid.ny - 1);
    let k1 = (k0 + 1).min(grid.nz - 1);

    let fx = x - i0 as f64;
    let fy = y - j0 as f64;
    let fz = z - k0 as f64;

    let v000 = field[[i0, j0, k0]];
    let v001 = field[[i0, j0, k1]];
    let v010 = field[[i0, j1, k0]];
    let v011 = field[[i0, j1, k1]];
    let v100 = field[[i1, j0, k0]];
    let v101 = field[[i1, j0, k1]];
    let v110 = field[[i1, j1, k0]];
    let v111 = field[[i1, j1, k1]];

    let v00 = v000.mul_add(1.0 - fx, v100 * fx);
    let v01 = v001.mul_add(1.0 - fx, v101 * fx);
    let v10 = v010.mul_add(1.0 - fx, v110 * fx);
    let v11 = v011.mul_add(1.0 - fx, v111 * fx);

    let v0 = v00 * (1.0 - fy) + v10 * fy;
    let v1 = v01 * (1.0 - fy) + v11 * fy;

    v0 * (1.0 - fz) + v1 * fz
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::error::KwaversError;

    fn ramp_grid(origin: [f64; 3]) -> (Grid, Array3<f64>) {
        let mut grid = Grid::new(4, 2, 2, 1e-3, 1e-3, 1e-3).unwrap();
        grid.origin = origin;
        let field = Array3::from_shape_fn([4, 2, 2], |[i, _, _]| (i * i) as f64);
        (grid, field)
    }

    /// Linear interpolation measures from the grid origin (kwavers#1695,
    /// #1729): halfway between samples 1 and 2 of `f = i²` gives 2.5.
    #[test]
    fn linear_interpolation_is_origin_aware() {
        let (grid, field) = ramp_grid([5e-3, -1e-3, 0.0]);
        let (x, y, z) = grid.coords(1, 0, 0);
        let value = interpolate_3d(
            &field,
            [x + 0.5 * grid.dx, y, z],
            &grid,
            &ReconstructionInterpolationMethod::Linear,
        )
        .unwrap();
        assert!((value - 2.5).abs() < 1e-12, "got {value}");
    }

    /// `Cubic` and `Sinc` have no kernel; they are refused instead of
    /// silently returning the trilinear value (for `f = x²` at 0.5 a cubic
    /// kernel must give 0.25, trilinear gives 0.5; kwavers#1695).
    #[test]
    fn unimplemented_kernels_are_refused() {
        let (grid, field) = ramp_grid([0.0; 3]);
        for method in [
            ReconstructionInterpolationMethod::Cubic,
            ReconstructionInterpolationMethod::Sinc,
        ] {
            let result = interpolate_3d(&field, [0.5e-3, 0.0, 0.0], &grid, &method);
            assert!(
                matches!(result, Err(KwaversError::FeatureNotAvailable(_))),
                "{method:?} must be refused, got {result:?}"
            );
        }
    }
}
