//! Small fixed-size 3-vector helpers shared by the geometry code.
//!
//! These are the single source for dot products, normalization and
//! point distances on `[f64; 3]`, so callers do not hand-roll `√(x² + y² + z²)`.

/// Dot product `a·b = a_x b_x + a_y b_y + a_z b_z`.
///
/// Accumulated with fused multiply-adds in the order `(a_x b_x + a_y b_y) + a_z b_z`,
/// which [`normalize3`] and [`distance3`] share, so `dot3(v, v)` is the exact
/// squared length they use.
#[must_use]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

/// Unit vector `v/|v|`, or `None` when the length `|v|` is zero (including
/// a squared length that underflows to zero) or not finite (a NaN or
/// infinite component, or a squared length that overflows).
///
/// Unlike [`normalize3`], there is no absolute length floor: a short but
/// valid vector, such as a 1 µm chord in metres, is normalized, and the
/// failure is reported instead of being returned as a zero vector.
#[must_use]
pub fn unit3(v: [f64; 3]) -> Option<[f64; 3]> {
    let norm = dot3(v, v).sqrt();
    (norm.is_finite() && norm > 0.0).then(|| v.map(|component| component / norm))
}

/// Unit vector `v/|v|`, or the zero vector when `|v|² ≤ f64::EPSILON` or is
/// not finite.
///
/// The floor is absolute, so vectors shorter than about 1.5 × 10⁻⁸ map to
/// zero; use [`unit3`] where the length can be small or a failure must be
/// told apart from a result.
#[must_use]
pub fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let mag_sq = dot3(v, v);
    if !mag_sq.is_finite() || mag_sq <= f64::EPSILON {
        return [0.0, 0.0, 0.0];
    }
    let mag = mag_sq.sqrt();
    [v[0] / mag, v[1] / mag, v[2] / mag]
}

/// Euclidean distance `|a − b|`.
#[must_use]
pub fn distance3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    dot3(d, d).sqrt()
}

/// Two unit vectors `(u, v)` that complete `normal` to a right-handed
/// orthonormal basis `(u, v, n̂)`.
#[must_use]
pub fn orthogonal_basis_from_normal3(normal: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let n = normalize3(normal);

    let v = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };

    let u = normalize3(cross3(v, n));
    let v = cross3(n, u);

    (u, v)
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}
