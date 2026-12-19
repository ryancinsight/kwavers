//! Regular and nearly singular element integrals for BEM assembly.
//!
//! Every boundary-element entry is a barycentric moment
//! `∫_e λ_m(y)·f(x, y) dA_y` of one of the kernels in `kernels.rs` over a
//! flat triangle e, seen from an observation point x. This module evaluates
//! them when x is **not** on e; `singular.rs` (Duffy) and `hypersingular.rs`
//! (Guiggiani finite part) handle x on e.
//!
//! ## Adaptive subdivision
//!
//! The symmetric degree-5 Dunavant rule (`TRIANGLE_7PT`) is accurate on a
//! (sub-)triangle whose diameter D is small against its distance d from x.
//! A sub-triangle with D > η·d is split into its four midpoint children,
//! recursively, until D ≤ η·d or a depth limit is reached (Sauter & Schwab
//! 2011, *Boundary Element Methods*, §5.3, admissibility of a panel for a
//! smooth rule). Because the barycentric coordinates of the parent are affine
//! on every child, the children carry the parent λ of their corners and the
//! moments stay with respect to the parent's shape functions.
//!
//! The 1/R³ hypersingular kernel needs this most: a fixed rule on a neighbour
//! element of a collocation point at distance ~h/6 leaves an O(1/h) relative
//! error in T, which no mesh refinement removes.
//!
//! ## References
//!
//! - Dunavant, D.A. (1985). *Int. J. Numer. Methods Eng.* 21(6):1129–1148.
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer, §5.

use kwavers_math::fft::Complex64;

use super::geometry::{
    add, barycentric_coords, cross, norm_sq, point_to_triangle_distance, scale, sub,
    triangle_area_normal, triangle_characteristic_length,
};
use super::green::green_helmholtz;
use super::quadrature::{integrate_shape_weighted, QuadPoint, TRIANGLE_3PT, TRIANGLE_7PT};
use super::singular::compute_singular_integrals;

/// Admissibility of a sub-triangle for the fixed 7-point rule.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Admissibility {
    /// Largest diameter/distance ratio integrated without splitting (η).
    pub(crate) ratio: f64,
    /// Deepest subdivision level.
    pub(crate) max_depth: usize,
}

impl Admissibility {
    /// η = ½ with up to 12 levels.
    pub(crate) const STANDARD: Self = Self {
        ratio: 0.5,
        max_depth: 12,
    };
}

/// A sub-triangle with the parent barycentric coordinates of its corners.
#[derive(Clone, Copy)]
struct Panel {
    corners: [[f64; 3]; 3],
    lambdas: [[f64; 3]; 3],
    depth: usize,
}

/// Barycentric moments `out[c][m] = ∫_e λ_m(y)·f(y)[c] dA` for an observation
/// point `x` off the element. Panels closer than the admissibility ratio are
/// subdivided; at `max_depth` they are integrated as they are.
pub(crate) fn element_moments<const K: usize, F>(
    mut kernel: F,
    nodes: [[f64; 3]; 3],
    x: [f64; 3],
    admissibility: Admissibility,
) -> [[Complex64; 3]; K]
where
    F: FnMut([f64; 3]) -> [Complex64; K],
{
    let mut out = [[Complex64::ZERO; 3]; K];
    let mut stack = vec![Panel {
        corners: nodes,
        lambdas: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        depth: 0,
    }];
    while let Some(panel) = stack.pop() {
        let [c0, c1, c2] = panel.corners;
        let diameter = triangle_characteristic_length(c0, c1, c2);
        let distance = point_to_triangle_distance(x, c0, c1, c2);
        if diameter > admissibility.ratio * distance && panel.depth < admissibility.max_depth {
            split(&panel, &mut stack);
            continue;
        }
        // Moments in the panel's own barycentrics, mapped to the parent's:
        // λ_parent = Σ_j λ_panel,j · λ_parent(corner j) (affine).
        let panel_moments = integrate_shape_weighted(&mut kernel, panel.corners, &TRIANGLE_7PT);
        for (acc, moments) in out.iter_mut().zip(panel_moments) {
            for (corner_lambda, value) in panel.lambdas.iter().zip(moments) {
                for (node_acc, &l) in acc.iter_mut().zip(corner_lambda) {
                    *node_acc += value * l;
                }
            }
        }
    }
    out
}

/// Push the four midpoint children of `panel`.
fn split(panel: &Panel, stack: &mut Vec<Panel>) {
    let mid = |p: [[f64; 3]; 3], i: usize, j: usize| scale(add(p[i], p[j]), 0.5);
    let (c, l) = (panel.corners, panel.lambdas);
    let (m01, m12, m20) = (mid(c, 0, 1), mid(c, 1, 2), mid(c, 2, 0));
    let (l01, l12, l20) = (mid(l, 0, 1), mid(l, 1, 2), mid(l, 2, 0));
    let depth = panel.depth + 1;
    for (corners, lambdas) in [
        ([c[0], m01, m20], [l[0], l01, l20]),
        ([m01, c[1], m12], [l01, l[1], l12]),
        ([m20, m12, c[2]], [l20, l12, l[2]]),
        ([m01, m12, m20], [l01, l12, l20]),
    ] {
        stack.push(Panel {
            corners,
            lambdas,
            depth,
        });
    }
}

/// Compute boundary integrals for a near-field element using adaptive subdivision.
///
/// When the collocation point is close to the element (but not on it), the integrand
/// is nearly singular and standard quadrature loses accuracy. This routine adaptively
/// subdivides the triangle into 4^depth sub-triangles and applies 7-point Gaussian
/// quadrature on each.
///
/// # Arguments
///
/// * `k` — wavenumber [rad/m]
/// * `r_i` — collocation (source) point
/// * `element_nodes` — triangle vertex coordinates `[p1, p2, p3]`
/// * `distance` — distance from `r_i` to the element
/// * `element_size` — characteristic element length (max edge)
///
/// # Returns
///
/// `(h_contrib, g_contrib)` — contributions to H and G matrices for the 3 element nodes.
pub(crate) fn compute_nearfield_integrals(
    k: f64,
    r_i: [f64; 3],
    element_nodes: [[f64; 3]; 3],
    distance: f64,
    element_size: f64,
) -> ([Complex64; 3], [Complex64; 3]) {
    let p1 = element_nodes[0];
    let p2 = element_nodes[1];
    let p3 = element_nodes[2];

    let (_area, normal) = triangle_area_normal(p1, p2, p3);

    let ratio = if distance > 0.0 {
        element_size / distance
    } else {
        f64::INFINITY
    };
    let depth = if ratio > 50.0 {
        3
    } else if ratio > 20.0 {
        2
    } else {
        1
    };

    let mut h_res = [Complex64::new(0.0, 0.0); 3];
    let mut g_res = [Complex64::new(0.0, 0.0); 3];

    let mut stack = Vec::new();
    stack.push((p1, p2, p3, 0usize));

    while let Some((t1, t2, t3, level)) = stack.pop() {
        if level < depth {
            let m12 = scale(add(t1, t2), 0.5);
            let m23 = scale(add(t2, t3), 0.5);
            let m31 = scale(add(t3, t1), 0.5);
            stack.push((t1, m12, m31, level + 1));
            stack.push((m12, t2, m23, level + 1));
            stack.push((m31, m23, t3, level + 1));
            stack.push((m12, m23, m31, level + 1));
            continue;
        }

        let c = cross(sub(t2, t1), sub(t3, t1));
        let area = 0.5 * norm_sq(c).sqrt();

        for &QuadPoint { bary, weight } in &TRIANGLE_7PT {
            let r = add(
                add(scale(t1, bary[0]), scale(t2, bary[1])),
                scale(t3, bary[2]),
            );
            let shape_fn = barycentric_coords(r, p1, p2, p3);
            let (g_val, grad_g) = green_helmholtz(k, r_i, r);
            let d_g_dn = grad_g[0] * normal[0] + grad_g[1] * normal[1] + grad_g[2] * normal[2];
            let w = weight * area;
            for m in 0..3 {
                h_res[m] += d_g_dn * shape_fn[m] * w;
                g_res[m] += g_val * shape_fn[m] * w;
            }
        }
    }

    (h_res, g_res)
}

/// Compute H and G boundary-integral contributions for a well-separated element.
///
/// ## Quadrature rule
///
/// Applies the 3-point symmetric Gaussian rule on the reference triangle with
/// barycentric coordinates and weights (Dunavant 1985, degree-2 exact):
///
/// ```text
/// ∫_T f dA ≈ Σ_{q=1}^{3} w_q · f(ξ_q, η_q) · Area(T)
/// ```
///
/// with nodes at (1/6, 1/6), (2/3, 1/6), (1/6, 2/3) and equal weights 1/3.
/// This rule integrates polynomials of degree ≤ 2 exactly.
///
/// ## Theorem (accuracy for non-singular regime)
///
/// For a smooth analytic integrand, a p-point Gaussian rule achieves O(h^{2p})
/// convergence.  The 3-point rule gives O(h⁶) on a uniform mesh of step h,
/// which suffices when the integrand G = e^{ikR}/(4πR) is non-singular (R > 0)
/// and the collocation point is separated by distance >> element_size.
///
/// ## Theorem (non-singular criterion)
///
/// The integrand G(x,y) is smooth over element T when dist(x, T) > C·h(T)
/// for a constant C ≈ 3–5 (see Sauter & Schwab 2011, §5.3).  Below this
/// threshold, `compute_nearfield_integrals` must be used to maintain accuracy.
///
/// # Returns
///
/// `(h_contrib, g_contrib)` — H and G matrix entries for the 3 element nodes.
pub(crate) fn compute_nonsingular_integrals(
    k: f64,
    r_i: [f64; 3],
    element_nodes: [[f64; 3]; 3],
) -> ([Complex64; 3], [Complex64; 3]) {
    let (_, normal) = triangle_area_normal(element_nodes[0], element_nodes[1], element_nodes[2]);
    let [h_res, g_res] = integrate_shape_weighted(
        |r| {
            let (g_val, grad_g) = green_helmholtz(k, r_i, r);
            let d_g_dn = grad_g[0] * normal[0] + grad_g[1] * normal[1] + grad_g[2] * normal[2];
            [d_g_dn, g_val]
        },
        element_nodes,
        &TRIANGLE_3PT,
    );
    (h_res, g_res)
}

/// CBIE element integrals `(∫ N_m ∂G/∂n_y dS, ∫ N_m G dS)` for collocation
/// node `i`: Duffy rule when `i` is a vertex of `element`, symmetric 3-point
/// rule otherwise. The Duffy rule is [`super::singular::compute_singular_integrals`].
pub(crate) fn cbie_element_integrals(
    k: f64,
    r_i: [f64; 3],
    i: usize,
    element: [usize; 3],
    element_nodes: [[f64; 3]; 3],
) -> ([Complex64; 3], [Complex64; 3]) {
    match element.iter().position(|&v| v == i) {
        Some(vertex_idx) => compute_singular_integrals(k, r_i, element_nodes, vertex_idx),
        None => compute_nonsingular_integrals(k, r_i, element_nodes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::bem::geometry::{cross, dot, sub, triangle_area_normal};

    /// `Σ_m w_m · p_m` for three points (or barycentric triples) and weights.
    fn affine(points: [[f64; 3]; 3], w: [f64; 3]) -> [f64; 3] {
        [
            w[2].mul_add(
                points[2][0],
                w[0].mul_add(points[0][0], w[1] * points[1][0]),
            ),
            w[2].mul_add(
                points[2][1],
                w[0].mul_add(points[0][1], w[1] * points[1][1]),
            ),
            w[2].mul_add(
                points[2][2],
                w[0].mul_add(points[0][2], w[1] * points[1][2]),
            ),
        ]
    }

    /// Shape-weighted moments of a constant are exact (A/3, Zienkiewicz &
    /// Taylor area-coordinate integral) on subdivided panels too, so the
    /// parent λ is carried through the children correctly.
    #[test]
    fn subdivided_moments_are_exact_for_constants() {
        let nodes = [[0.3, -0.2, 0.1], [1.4, 0.2, -0.3], [0.1, 1.1, 0.6]];
        let (area, normal) = triangle_area_normal(nodes[0], nodes[1], nodes[2]);
        // x just above the element forces several subdivision levels.
        let x = add(affine(nodes, [0.2, 0.3, 0.5]), scale(normal, 1e-3));
        let [one] = element_moments(
            |_| [Complex64::new(1.0, 0.0)],
            nodes,
            x,
            Admissibility::STANDARD,
        );
        for m in one {
            assert!((m.re - area / 3.0).abs() < 1e-13);
        }
    }

    /// A near-singular 1/R³ integral (the leading term of the hypersingular
    /// kernel): ∫ z/R³ dA over a triangle seen from height z is the solid
    /// angle it subtends (Van Oosterom & Strackee 1983, IEEE Trans. Biomed.
    /// Eng. 30(2):125), reproduced to 1e-6 at z = 0.02 of the edge length.
    #[test]
    fn near_singular_solid_angle_is_accurate() {
        let nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let z = 0.02;
        let x = [0.25, 0.25, z];
        let [m] = element_moments(
            |y| {
                let d = sub(y, x);
                let r = dot(d, d).sqrt();
                [Complex64::new(z / (r * r * r), 0.0)]
            },
            nodes,
            x,
            Admissibility::STANDARD,
        );
        let total: f64 = m.iter().map(|v| v.re).sum();
        let [a, b, c] = nodes.map(|p| sub(p, x));
        let (la, lb, lc) = (dot(a, a).sqrt(), dot(b, b).sqrt(), dot(c, c).sqrt());
        let num = dot(a, cross(b, c)).abs();
        let den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
        let omega = 2.0 * num.atan2(den);
        assert!((total - omega).abs() < 1e-6 * omega, "{total} vs {omega}");
    }
}
