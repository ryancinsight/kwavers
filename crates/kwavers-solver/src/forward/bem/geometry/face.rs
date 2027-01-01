//! Adapt solver coordinates to Gaia without constructing an indexed mesh.
//! The solver stores binary64 nodes, matching Gaia's Point3r and Vector3r.
use gaia::domain::core::scalar::{Point3r, Vector3r};
use gaia::domain::geometry::triangle_cross;

/// Gaia owns the relative altitude test and the range-safe cross length.
/// Keep twice the area until the final conversion to avoid halving small
/// components before summing incident faces.
#[inline]
pub(crate) fn measure(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<(Vector3r, f64)> {
    let [a, b, c] = [a, b, c].map(|[x, y, z]| Point3r::new(x, y, z));
    triangle_cross(&a, &b, &c)
}

/// Load assembly only consumes area, so it never computes a unit normal.
#[inline]
pub(crate) fn area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    measure(a, b, c).map_or(0.0, |(_, twice)| 0.5 * twice)
}

/// Sum oriented face vectors before normalization. The factor two cancels
/// and opposite windings cancel exactly for equal and opposite vectors.
pub(crate) fn accumulate(
    faces: impl IntoIterator<Item = [usize; 3]>,
    point: impl Fn(usize) -> [f64; 3],
    mut add: impl FnMut(usize, Vector3r),
) {
    for indices in faces {
        let [a, b, c] = indices.map(&point);
        if let Some((cross, _)) = measure(a, b, c) {
            for index in indices {
                add(index, cross);
            }
        }
    }
}

/// A zero sum has no preferred direction. The two public consumers retain
/// their own convention for vertices with no incident resultant.
#[inline]
pub(crate) fn direction(sum: Vector3r) -> Option<[f64; 3]> {
    // The direction is homogeneous of degree zero. Divide by the largest
    // component first, so the squared length is in [1, 3] even if the
    // unscaled norm exceeds MAX. Never form the reciprocal of a tiny scale.
    let scale = sum[0].abs().max(sum[1].abs()).max(sum[2].abs());
    if scale == 0.0 {
        return None;
    }
    let [x, y, z] = components(sum, scale);
    let scaled = Vector3r::new(x, y, z);
    Some(components(scaled, scaled.norm_squared().sqrt()))
}

#[inline]
pub(super) fn components(v: Vector3r, length: f64) -> [f64; 3] {
    [v[0] / length, v[1] / length, v[2] / length]
}
