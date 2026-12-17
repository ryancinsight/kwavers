//! Discrete numerics for the Gor'kov field evaluation: the
//! gradient stencil, parabolic minimum refinement and the
//! symmetric 3×3 eigenvalue solve behind the stiffness tensor.

use leto::Array3;

/// `F = −∇U` by second-order central differences (second-order
/// one-sided stencils on the boundary planes).
pub(super) fn gradient_negated(u: &Array3<f64>, spacing_m: [f64; 3]) -> [Array3<f64>; 3] {
    let shape = u.shape();
    let mut force: [Array3<f64>; 3] = [
        Array3::zeros(shape),
        Array3::zeros(shape),
        Array3::zeros(shape),
    ];
    for axis in 0..3 {
        let h = spacing_m[axis];
        let n = shape[axis];
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let idx = [i, j, k];
                    let m = idx[axis];
                    let mut lo = idx;
                    let mut hi = idx;
                    let deriv = if m == 0 {
                        hi[axis] = 2;
                        let mid = {
                            let mut t = idx;
                            t[axis] = 1;
                            u[[t[0], t[1], t[2]]]
                        };
                        (-3.0 * u[[i, j, k]] + 4.0 * mid - u[[hi[0], hi[1], hi[2]]]) / (2.0 * h)
                    } else if m == n - 1 {
                        lo[axis] = n - 3;
                        let mid = {
                            let mut t = idx;
                            t[axis] = n - 2;
                            u[[t[0], t[1], t[2]]]
                        };
                        (3.0 * u[[i, j, k]] - 4.0 * mid + u[[lo[0], lo[1], lo[2]]]) / (2.0 * h)
                    } else {
                        lo[axis] = m - 1;
                        hi[axis] = m + 1;
                        (u[[hi[0], hi[1], hi[2]]] - u[[lo[0], lo[1], lo[2]]]) / (2.0 * h)
                    };
                    force[axis][[i, j, k]] = -deriv;
                }
            }
        }
    }
    force
}

/// Vertex offset of the parabola through `(−1, u_lo), (0, u_0),
/// (1, u_hi)`, clamped to `[−1, 1]`; 0 when the three points are not
/// convex along the axis.
pub(super) fn parabolic_offset(u_lo: f64, u_0: f64, u_hi: f64) -> f64 {
    let denom = u_lo - 2.0 * u_0 + u_hi;
    if denom <= 0.0 {
        return 0.0;
    }
    (0.5 * (u_lo - u_hi) / denom).clamp(-1.0, 1.0)
}

/// Eigenvalues of a symmetric 3×3 matrix, ascending (Kopp's
/// trigonometric method).
pub(super) fn symmetric_eigenvalues(a: [[f64; 3]; 3]) -> [f64; 3] {
    let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if p1 == 0.0 {
        let mut diag = [a[0][0], a[1][1], a[2][2]];
        diag.sort_by(f64::total_cmp);
        return diag;
    }
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    let p2 = (a[0][0] - q).powi(2) + (a[1][1] - q).powi(2) + (a[2][2] - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    // B = (A − qI)/p; det(B)/2 ∈ [−1, 1] sets the eigenvalue angles.
    let b = [
        [(a[0][0] - q) / p, a[0][1] / p, a[0][2] / p],
        [a[0][1] / p, (a[1][1] - q) / p, a[1][2] / p],
        [a[0][2] / p, a[1][2] / p, (a[2][2] - q) / p],
    ];
    let det_b = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[1][2])
        - b[0][1] * (b[0][1] * b[2][2] - b[1][2] * b[0][2])
        + b[0][2] * (b[0][1] * b[1][2] - b[1][1] * b[0][2]);
    let phi = if det_b / 2.0 <= -1.0 {
        std::f64::consts::PI / 3.0
    } else if det_b / 2.0 >= 1.0 {
        0.0
    } else {
        (det_b / 2.0).acos() / 3.0
    };
    let eig1 = q + 2.0 * p * phi.cos();
    let eig3 = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
    let eig2 = 3.0 * q - eig1 - eig3;
    let mut out = [eig3, eig2, eig1];
    out.sort_by(f64::total_cmp);
    out
}
