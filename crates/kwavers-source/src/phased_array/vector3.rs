//! Three-vector geometry shared by the aperture constructors and the phase
//! law: one copy of each helper for the whole phased-array module.

/// Orthonormal in-plane basis `(u, v)` for the plane perpendicular to
/// `normal`: `u` is the projection of `+x` (or `+y` when `normal` is
/// near-parallel to `+x`), and `v = normal x u`.
pub(super) fn plane_basis(normal: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let n = normalize(normal);
    let hint = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let along = dot(hint, n);
    let u = normalize([
        hint[0] - along * n[0],
        hint[1] - along * n[1],
        hint[2] - along * n[2],
    ]);
    let v = cross(n, u);
    (u, v)
}

pub(super) fn offset(centre: [f64; 3], u: [f64; 3], v: [f64; 3], du: f64, dv: f64) -> [f64; 3] {
    [
        du.mul_add(u[0], dv.mul_add(v[0], centre[0])),
        du.mul_add(u[1], dv.mul_add(v[1], centre[1])),
        du.mul_add(u[2], dv.mul_add(v[2], centre[2])),
    ]
}

/// Euclidean distance between two points \[m\].
pub(super) fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt()
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub(super) fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = norm(a);
    if n == 0.0 {
        return a;
    }
    [a[0] / n, a[1] / n, a[2] / n]
}
