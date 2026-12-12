//! Staggered velocity samples at half-integer positions, reconstructed
//! at pressure nodes by local averaging or periodic Fourier interpolation.

use leto::Array3;

/// Shared by the sparse recorder and full-field linear interpolation.
#[inline]
pub(crate) fn linear_sample(
    index: [usize; 3],
    axis: usize,
    sample: impl Fn([usize; 3]) -> f64,
) -> f64 {
    let mut previous = index;
    let left = if previous[axis] == 0 {
        0.0
    } else {
        previous[axis] -= 1;
        sample(previous)
    };
    left.midpoint(sample(index))
}

/// Reconstruct velocity at pressure nodes by a two-point average.
///
/// For data at positions (i + ½)h, interior samples average i−1 and i.
/// The first plane uses a zero ghost and returns half the input, even for
/// a singleton axis. A mode at P points per wavelength has interior gain
/// cos(π/P), so a 4-point wave loses about 29.3% of its amplitude. This
/// second-order estimate costs linear time and one output array.
///
/// For periodic data see [`super::interpolate_staggered_to_collocated_spectral`].
///
/// # Panics
/// Panics unless axis is 0 (x), 1 (y) or 2 (z).
#[must_use]
pub fn interpolate_staggered_to_collocated_linear(u: &Array3<f64>, axis: usize) -> Array3<f64> {
    assert!(axis < 3, "axis must be 0, 1, or 2, got {axis}");
    Array3::from_shape_fn(u.shape(), |index| linear_sample(index, axis, |at| u[at]))
}

/// Original name for the zero-ghost, two-point linear interpolator.
pub use interpolate_staggered_to_collocated_linear as interpolate_staggered_to_collocated;

#[cfg(test)]
mod tests {
    use super::*;
    use leto::Array3;

    // ── Theorem: uniform field, axis-0 interpolation ─────────────────────────
    //
    // For ux[i] = v (constant), the staggered-to-collocated result must be:
    //   u_ns[0]    = v / 2     (ghost cell = 0, so average = (0 + v)/2)
    //   u_ns[i≥1]  = v         (average of two equal values)
    #[test]
    fn test_uniform_field_axis0() {
        let u = Array3::from_elem([4, 1, 1], 2.0_f64);
        let u_ns = interpolate_staggered_to_collocated(&u, 0);

        assert!((u_ns[[0, 0, 0]] - 1.0).abs() < f64::EPSILON * 4.0);
        assert!((u_ns[[1, 0, 0]] - 2.0).abs() < f64::EPSILON * 4.0);
        assert!((u_ns[[3, 0, 0]] - 2.0).abs() < f64::EPSILON * 4.0);
    }

    // ── Theorem: uniform field, axis-1 interpolation ─────────────────────────
    #[test]
    fn test_uniform_field_axis1() {
        let u = Array3::from_elem([1, 4, 1], 3.0_f64);
        let u_ns = interpolate_staggered_to_collocated(&u, 1);

        assert!((u_ns[[0, 0, 0]] - 1.5).abs() < f64::EPSILON * 4.0);
        assert!((u_ns[[0, 2, 0]] - 3.0).abs() < f64::EPSILON * 4.0);
    }

    // ── Theorem: linearly varying field, axis-0 ──────────────────────────────
    //
    // For ux[i] = i:
    //   u_ns[0] = 0/2 = 0.0
    //   u_ns[i] = (i-1 + i)/2 = i - 0.5  for i ≥ 1
    #[test]
    fn test_linearly_varying_axis0() {
        let mut u = Array3::zeros([5, 1, 1]);
        for i in 0..5usize {
            u[[i, 0, 0]] = i as f64;
        }
        let u_ns = interpolate_staggered_to_collocated(&u, 0);

        let expected = [0.0_f64, 0.5, 1.5, 2.5, 3.5];
        for i in 0..5 {
            assert!(
                (u_ns[[i, 0, 0]] - expected[i]).abs() < 1e-14,
                "axis=0, i={i}: expected {}, got {}",
                expected[i],
                u_ns[[i, 0, 0]]
            );
        }
    }

    // ── Theorem: linearly varying field, axis-2 ──────────────────────────────
    #[test]
    fn test_linearly_varying_axis2() {
        let mut u = Array3::zeros([1, 1, 5]);
        for k in 0..5usize {
            u[[0, 0, k]] = k as f64;
        }
        let u_ns = interpolate_staggered_to_collocated(&u, 2);

        let expected = [0.0_f64, 0.5, 1.5, 2.5, 3.5];
        for k in 0..5 {
            assert!(
                (u_ns[[0, 0, k]] - expected[k]).abs() < 1e-14,
                "axis=2, k={k}: expected {}, got {}",
                expected[k],
                u_ns[[0, 0, k]]
            );
        }
    }

    // ── Theorem: singleton axis produces correct half-value ───────────────────
    //
    // For a 1×1×1 grid, the interpolation reduces to u[0]/2.
    #[test]
    fn test_singleton_axis0() {
        let u = Array3::from_elem([1, 1, 1], 6.0_f64);
        let u_ns = interpolate_staggered_to_collocated(&u, 0);
        assert!((u_ns[[0, 0, 0]] - 3.0).abs() < f64::EPSILON * 4.0);
    }

    // ── Theorem: 3-D consistency check ───────────────────────────────────────
    //
    // Interpolating a uniform field (value=v) along any axis must yield
    // v on interior cells and v/2 on the boundary row.
    #[test]
    fn test_3d_consistency() {
        let v = 4.0_f64;
        let u = Array3::from_elem([8, 8, 8], v);

        for axis in 0..3usize {
            let u_ns = interpolate_staggered_to_collocated(&u, axis);
            // Interior cells
            assert!(
                (u_ns[[4, 4, 4]] - v).abs() < 1e-12,
                "axis={axis} interior mismatch"
            );
            // Boundary cell (index 0 along the interpolated axis)
            let boundary_val = match axis {
                0 => u_ns[[0, 4, 4]],
                1 => u_ns[[4, 0, 4]],
                _ => u_ns[[4, 4, 0]],
            };
            assert!(
                (boundary_val - v * 0.5).abs() < 1e-12,
                "axis={axis} boundary mismatch: expected {}, got {boundary_val}",
                v * 0.5
            );
        }
    }
}

#[cfg(test)]
mod axis_regressions {
    use super::*;

    #[test]
    fn singleton_component_never_mixes_adjacent_z_planes() {
        for (axis, shape) in [(0, [1, 2, 3]), (1, [2, 1, 3])] {
            let field = Array3::from_shape_fn(shape, |[_, _, k]| 2.0 * (k + 1) as f64);
            let out = interpolate_staggered_to_collocated(&field, axis);
            assert_eq!(out[[0, 0, 1]], 2.0);
            assert_eq!(out[[0, 0, 2]], 3.0);
        }
    }

    #[test]
    #[should_panic(expected = "axis must be")]
    fn invalid_axis_is_rejected() {
        let _ = interpolate_staggered_to_collocated(&Array3::ones((2, 2, 3)), 3);
    }
}
