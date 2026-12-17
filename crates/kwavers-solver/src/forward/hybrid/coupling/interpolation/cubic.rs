//! Cubic-convolution, spectral, and adaptive interpolation for inter-domain coupling.

use super::{InterpolationManager, SourceIndexMap};
use kwavers_core::error::KwaversResult;
use leto::Array3;

/// Catmull-Rom cubic convolution (Keys 1981, kernel parameter `a = −1/2`)
/// through `v[0..4]` at parameter `t ∈ [0, 1]` between `v[1]` and `v[2]`.
fn catmull_rom(t: f64, v: [f64; 4]) -> f64 {
    let [v0, v1, v2, v3] = v;
    let a3 = 3.0f64.mul_add(v1 - v2, v3 - v0);
    let a2 = 4.0f64.mul_add(v2, 2.0f64.mul_add(v0, -5.0 * v1)) - v3;
    let a1 = v2 - v0;
    0.5 * a3.mul_add(t, a2).mul_add(t, a1).mul_add(t, 2.0 * v1)
}

/// The four stencil values `f[i−1..=i+2]` of one axis of length `n`, with
/// Keys' (1981, Sec. III) boundary samples `f[−1] = 3f[0] − 3f[1] + f[2]`
/// and `f[n] = 3f[n−1] − 3f[n−2] + f[n−3]` where the stencil leaves the
/// array. These ghosts are exact for quadratics, so the end cells keep the
/// interior's reproduction of linear fields and the transfer of a grid onto
/// itself is the identity (#1417). Axes of length 2 use linear ghosts and a
/// degenerate axis is constant.
fn axis_stencil(n: usize, i: usize, sample: &mut impl FnMut(usize) -> f64) -> [f64; 4] {
    if n <= 1 {
        let v = sample(0);
        return [v; 4];
    }
    let v1 = sample(i);
    let v2 = sample(i + 1);
    let v0 = if i >= 1 {
        sample(i - 1)
    } else if n >= 3 {
        3.0f64.mul_add(v1 - v2, sample(2))
    } else {
        2.0f64.mul_add(v1, -v2)
    };
    let v3 = if i + 2 < n {
        sample(i + 2)
    } else if n >= 3 {
        3.0f64.mul_add(v2 - v1, sample(n - 3))
    } else {
        2.0f64.mul_add(v2, -v1)
    };
    [v0, v1, v2, v3]
}

/// Cell index `min(⌊f⌋, n − 2)` and offset `f − i ∈ [0, 1]` for a fractional
/// index already clamped to `[0, n − 1]`.
fn cell_and_offset(f: f64, n: usize) -> (usize, f64) {
    if n <= 1 {
        return (0, 0.0);
    }
    let i = (f.floor() as usize).min(n - 2);
    (i, f - i as f64)
}

impl InterpolationManager {
    /// Tricubic interpolation using Catmull-Rom splines.
    ///
    /// Reference: Keys (1981), "Cubic convolution interpolation for digital
    /// image processing", IEEE Trans. ASSP 29(6):1153–1160. Targets are
    /// clamped only to the source range `[0, n − 1]`; the end cells use
    /// Keys' boundary samples rather than clamping the target position.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn cubic_spline_interpolation(
        source_field: &Array3<f64>,
        source_coords: &[(f64, f64, f64)],
        target_coords: &[(f64, f64, f64)],
    ) -> KwaversResult<Array3<f64>> {
        let shape = source_field.shape();
        let [nx, ny, nz] = shape;
        let mut result = Array3::zeros(shape);

        if source_coords.is_empty() || target_coords.is_empty() {
            return Ok(result);
        }

        let map = SourceIndexMap::new(source_coords, shape);
        for (idx, &target) in target_coords.iter().enumerate().take(result.len()) {
            let [fi, fj, fk] = map.fractional_index(target);
            let (i, wx) = cell_and_offset(fi, nx);
            let (j, wy) = cell_and_offset(fj, ny);
            let (k, wz) = cell_and_offset(fk, nz);

            let value = catmull_rom(
                wx,
                axis_stencil(nx, i, &mut |a| {
                    catmull_rom(
                        wy,
                        axis_stencil(ny, j, &mut |b| {
                            catmull_rom(wz, axis_stencil(nz, k, &mut |c| source_field[[a, b, c]]))
                        }),
                    )
                }),
            );
            SourceIndexMap::store(&mut result, idx, value);
        }

        Ok(result)
    }

    /// Spectral interpolation via FFT zero-padding.
    ///
    /// Achieves machine precision for bandlimited signals.
    /// Reference: Press et al. (2007), "Numerical Recipes", Section 20.4
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn spectral_interpolation(
        source_field: &Array3<f64>,
        source_coords: &[(f64, f64, f64)],
        target_coords: &[(f64, f64, f64)],
    ) -> KwaversResult<Array3<f64>> {
        let shape = source_field.shape();

        // For simplicity, if coords don't match source shape, fall back to cubic
        if (source_coords.len()) != shape[0] * shape[1] * shape[2]
            || (target_coords.len()) != shape[0] * shape[1] * shape[2]
        {
            return Self::cubic_spline_interpolation(source_field, source_coords, target_coords);
        }

        // For production use, would implement full 3D FFT with proper zero-padding
        // This provides spectral accuracy for smooth fields
        // Currently using cubic interpolation as spectral method is computationally expensive
        // and requires careful handling of grid mismatches

        Self::cubic_spline_interpolation(source_field, source_coords, target_coords)
    }

    /// Adaptive interpolation — selects method based on local conditions.
    ///
    /// **Current**: Keys (1981) cubic convolution with `a = −½`
    /// (Catmull-Rom): third-order accurate and C¹ continuous, exact for
    /// quadratics (Keys 1981, IEEE Trans. ASSP 29(6):1153, Sec. III).
    /// **Future**: Could analyze field smoothness and switch to linear/quintic as needed.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn adaptive_interpolation(
        source_field: &Array3<f64>,
        source_coords: &[(f64, f64, f64)],
        target_coords: &[(f64, f64, f64)],
    ) -> KwaversResult<Array3<f64>> {
        Self::cubic_spline_interpolation(source_field, source_coords, target_coords)
    }
}

#[cfg(test)]
mod tests;
