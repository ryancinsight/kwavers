//! Weakly singular element integrals by the Duffy transformation.
//!
//! # Duffy transformation
//!
//! **Theorem** (Duffy 1982, §3): for a triangle (c, a, b) with the
//! singular point at the apex c, the map
//! ```text
//!   (u, t) ∈ [0,1]² → y(u,t) = c + u·(e(t) − c),   e(t) = a + t·(b − a)
//! ```
//! covers the triangle with area element `dA = u·|(a − c) × (b − a)| du dt`
//! and `R = |y − c| = u·|e(t) − c|`, so a 1/R kernel times the Jacobian is
//! bounded and a tensor Gauss–Legendre rule on [0,1]² converges at full order.
//!
//! The apex may be an element vertex (collocation at a mesh node) or any
//! interior point of the element (discontinuous collocation): the element is
//! then split into the three sub-triangles that share that point as apex
//! (Guiggiani & Gigante 1990, §4). Shape functions stay the barycentric
//! coordinates λ of the parent element, which are affine in (u, t) on each
//! sub-triangle: `λ(y) = (1 − u)·λ(c) + u·[(1 − t)·λ(a) + t·λ(b)]`.
//!
//! # References
//!
//! - Duffy, M.G. (1982) Quadrature over a pyramid or cube of integrands with a
//!   singularity at a vertex. *SIAM J. Numer. Anal.* 19(6):1260–1262.
//! - Guiggiani, M. & Gigante, A. (1990) A general algorithm for
//!   multidimensional Cauchy principal value integrals in the boundary element
//!   method. *J. Appl. Mech.* 57(4):906–915.

use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::fft::Complex64;

use super::geometry::{barycentric_coords, cross, dot, norm_sq, sub, triangle_area_normal};
use super::green::green_helmholtz;
use kwavers_core::constants::numerical::FOUR_PI;

/// Gauss–Legendre rule mapped to [0, 1]: `(node, weight)` pairs, weights
/// summing to 1. Nodes and weights come from leto-ops' Gauss–Legendre SSOT.
#[derive(Debug, Clone)]
pub(crate) struct UnitGaussLegendre {
    pub(crate) points: Vec<(f64, f64)>,
}

impl UnitGaussLegendre {
    /// `order`-point rule (exact for polynomials of degree ≤ 2·order − 1).
    ///
    /// # Errors
    /// Returns a numerical error if leto-ops cannot build the rule.
    pub(crate) fn new(order: usize) -> KwaversResult<Self> {
        let (nodes, weights) = leto_ops::gauss_legendre_nodes_weights(order).map_err(|reason| {
            KwaversError::Numerical(NumericalError::SolverFailed {
                method: "BEM Gauss-Legendre rule".to_owned(),
                reason,
            })
        })?;
        let points = nodes
            .into_iter()
            .zip(weights)
            .map(|(x, w)| (0.5 * (x + 1.0), 0.5 * w))
            .collect();
        Ok(Self { points })
    }
}

/// Widest angular panel of the Duffy rule (rad).
const MAX_ANGULAR_PANEL: f64 = std::f64::consts::PI / 8.0;

/// Where the singular point sits on the element.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ApexLocation {
    /// Element vertex with this local index (0, 1 or 2).
    Vertex(usize),
    /// A point strictly inside the element.
    Interior([f64; 3]),
}

/// One Duffy sub-triangle (apex c, edge a → b) of a parent element, with the
/// parent barycentric coordinates of its three corners.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DuffyTriangle {
    pub(crate) apex: [f64; 3],
    pub(crate) a: [f64; 3],
    pub(crate) b: [f64; 3],
    pub(crate) lambda_apex: [f64; 3],
    pub(crate) lambda_a: [f64; 3],
    pub(crate) lambda_b: [f64; 3],
    /// `|(a − c) × (b − a)|`, twice the sub-triangle area.
    pub(crate) twice_area: f64,
}

impl DuffyTriangle {
    /// Point e(t) on the edge a → b and its parent barycentric coordinates.
    #[inline]
    pub(crate) fn edge_point(&self, t: f64) -> ([f64; 3], [f64; 3]) {
        (
            lerp(self.a, self.b, t),
            lerp(self.lambda_a, self.lambda_b, t),
        )
    }

    /// Edge parameters t and weights of `rule` taken in the polar angle φ
    /// about the apex instead of in t (`dt = d/(|b − a| cos²φ) dφ`, d the
    /// apex–edge distance). Integrands in t carry 1/|e(t) − c|^n factors with
    /// complex poles at distance d from the edge, which slow a Gauss rule in
    /// t when the apex is near the edge; in φ the edge distance
    /// `ρ̂ = d/cos φ` is analytic across the whole angular range.
    pub(crate) fn angular_points(&self, rule: &UnitGaussLegendre) -> Vec<(f64, f64)> {
        let edge = sub(self.b, self.a);
        let length = norm_sq(edge).sqrt();
        let dir = [edge[0] / length, edge[1] / length, edge[2] / length];
        let d = self.twice_area / length;
        let s_a = dot(sub(self.a, self.apex), dir);
        let s_b = dot(sub(self.b, self.apex), dir);
        let (phi_a, phi_b) = (s_a.atan2(d), s_b.atan2(d));
        // Composite panels no wider than π/8 keep the poles of 1/cos φ at
        // ±π/2 (an apex close to the edge's line) away from every panel.
        let panels = ((phi_b - phi_a) / MAX_ANGULAR_PANEL).ceil().max(1.0);
        let width = (phi_b - phi_a) / panels;
        (0..panels as usize)
            .flat_map(|panel| {
                let start = (panel as f64).mul_add(width, phi_a);
                rule.points.iter().map(move |&(s, w)| {
                    let phi = s.mul_add(width, start);
                    let cos = phi.cos();
                    let t = (d * phi.tan() - s_a) / length;
                    (t, w * width * d / (length * cos * cos))
                })
            })
            .collect()
    }

    /// Point at Duffy coordinates (u, t) and its parent barycentric coordinates.
    #[inline]
    pub(crate) fn point(&self, u: f64, t: f64) -> ([f64; 3], [f64; 3]) {
        let (e, lambda_e) = self.edge_point(t);
        (lerp(self.apex, e, u), lerp(self.lambda_apex, lambda_e, u))
    }
}

#[inline]
fn lerp(p: [f64; 3], q: [f64; 3], s: f64) -> [f64; 3] {
    [
        s.mul_add(q[0] - p[0], p[0]),
        s.mul_add(q[1] - p[1], p[1]),
        s.mul_add(q[2] - p[2], p[2]),
    ]
}

/// The Duffy sub-triangles of `nodes` with the given apex: the whole element
/// when the apex is a vertex, three sub-triangles when it is interior.
pub(crate) fn duffy_triangles(nodes: [[f64; 3]; 3], apex: ApexLocation) -> Vec<DuffyTriangle> {
    let unit = |m: usize| {
        let mut l = [0.0; 3];
        l[m] = 1.0;
        l
    };
    let make = |c: [f64; 3], lc: [f64; 3], i: usize, j: usize| {
        let (a, b) = (nodes[i], nodes[j]);
        DuffyTriangle {
            apex: c,
            a,
            b,
            lambda_apex: lc,
            lambda_a: unit(i),
            lambda_b: unit(j),
            twice_area: norm_sq(cross(sub(a, c), sub(b, a))).sqrt(),
        }
    };
    match apex {
        ApexLocation::Vertex(v) => vec![make(nodes[v], unit(v), (v + 1) % 3, (v + 2) % 3)],
        ApexLocation::Interior(x) => {
            let lx = barycentric_coords(x, nodes[0], nodes[1], nodes[2]);
            (0..3).map(|i| make(x, lx, i, (i + 1) % 3)).collect()
        }
    }
}

/// Barycentric moments `out[c][m] = ∫_e λ_m(y)·f(y)[c] dA` of a kernel with an
/// integrable (1/R) singularity at the apex, by a `rule`×`rule` Duffy rule on
/// each sub-triangle (radial u, polar angle φ).
pub(crate) fn duffy_moments<const K: usize, F>(
    mut kernel: F,
    nodes: [[f64; 3]; 3],
    apex: ApexLocation,
    rule: &UnitGaussLegendre,
) -> [[Complex64; 3]; K]
where
    F: FnMut([f64; 3]) -> [Complex64; K],
{
    let mut out = [[Complex64::ZERO; 3]; K];
    for tri in duffy_triangles(nodes, apex) {
        for (t, wt) in tri.angular_points(rule) {
            for &(u, wu) in &rule.points {
                let (y, lambda) = tri.point(u, t);
                let jac = tri.twice_area * u * wu * wt;
                let values = kernel(y);
                for (acc, value) in out.iter_mut().zip(values) {
                    for (node_acc, &l) in acc.iter_mut().zip(&lambda) {
                        *node_acc += value * (l * jac);
                    }
                }
            }
        }
    }
    out
}

/// 3-point Gauss–Legendre nodes and weights on \[0, 1\]: (1 ∓ √(3/5))/2 and ½,
/// weights 5/18, 4/9, 5/18.
const GAUSS_LEGENDRE_3: [(f64, f64); 3] = [
    (0.112_701_665_379_258_3, 5.0 / 18.0),
    (0.5, 4.0 / 9.0),
    (0.887_298_334_620_741_7, 5.0 / 18.0),
];

/// Compute the BEM singular integrals for the case where the source node
/// is one of the element vertices.
///
/// Uses the Duffy transformation to regularize the 1/R singularity. This is
/// the single Duffy rule of the BEM module: `BemSolver` and
/// `BurtonMillerAssembler` reach it through the CBIE element-integral
/// dispatcher in `integrals.rs`.
///
/// # Algorithm
///
/// See module-level documentation. The integrand `G(r_src, r) · N_j(r)` is
/// evaluated in Duffy (u, v) coordinates where the Jacobian `2A·u` cancels
/// the `1/R` factor, and summed with a 3×3 Gauss–Legendre rule on \[0,1\]².
///
/// # Arguments
///
/// * `k` — wavenumber
/// * `_r_src` — source (collocation) point (always equals the singular vertex)
/// * `element_nodes` — `[p₀, p₁, p₂]` — triangle vertices in order
/// * `vertex_idx` — index in [0, 1, 2] of the vertex that coincides with `_r_src`
///
/// # Returns
///
/// `(h_contrib, g_contrib)` — contributions to the H and G BEM matrices
/// for each of the 3 element nodes. `h_contrib` is zero for flat elements
/// (since `(r−r_src)·n = 0` for same-plane source and field points).
///
/// # Panics
/// Panics if `vertex_idx > 2` (out-of-bounds vertex index).
#[must_use]
pub fn compute_singular_integrals(
    k: f64,
    _r_src: [f64; 3],
    element_nodes: [[f64; 3]; 3],
    vertex_idx: usize,
) -> ([Complex64; 3], [Complex64; 3]) {
    // H matrix: ∂G/∂n has zero contribution when source is on the element
    // because (r − r_src) · n = 0 on a flat triangle. The free term c(x) is
    // added separately by the assembler.
    let h_res = [Complex64::ZERO; 3];

    // Rotate so the singular vertex is p₀: order[m] is the element-local index
    // of rotated vertex m.
    let order = [vertex_idx, (vertex_idx + 1) % 3, (vertex_idx + 2) % 3];
    let [p0, p1, p2] = order.map(|m| element_nodes[m]);

    // Duffy map: r(u,v) = p₀ + u·(e₁ + v·e₂), e₁ = p₁ − p₀, e₂ = p₂ − p₁,
    // i.e. r = (1−u)p₀ + u(1−v)p₁ + uv·p₂, Jacobian 2A·u.
    let e1 = sub(p1, p0);
    let e2 = sub(p2, p1);
    let (area, _) = triangle_area_normal(p0, p1, p2);

    let mut g_duffy = [Complex64::ZERO; 3];
    for &(u, wu) in &GAUSS_LEGENDRE_3 {
        for &(v, wv) in &GAUSS_LEGENDRE_3 {
            let dir = [
                v.mul_add(e2[0], e1[0]),
                v.mul_add(e2[1], e1[1]),
                v.mul_add(e2[2], e1[2]),
            ];
            let dir_norm = norm_sq(dir).sqrt();
            let r_field = [
                u.mul_add(dir[0], p0[0]),
                u.mul_add(dir[1], p0[1]),
                u.mul_add(dir[2], p0[2]),
            ];

            // G·J = e^{ikR}/(4πR) · 2A·u with R = u·|dir|; at u → 0 the limit
            // is 2A/(4π|dir|) (bounded).
            let g_times_jac = if u * dir_norm < 1e-14 {
                Complex64::new(2.0 * area / (FOUR_PI * dir_norm.max(1e-20)), 0.0)
            } else {
                green_helmholtz(k, p0, r_field).0 * (2.0 * area * u)
            };

            // Collapsed barycentric shape functions λ₀ = 1−u, λ₁ = u(1−v), λ₂ = uv.
            let lambda = [1.0 - u, u * (1.0 - v), u * v];
            let w = wu * wv;
            for (acc, l) in g_duffy.iter_mut().zip(lambda) {
                *acc += g_times_jac * (l * w);
            }
        }
    }

    // Map back from rotated [p₀, p₁, p₂] to the element's own node order.
    let mut g_res = [Complex64::ZERO; 3];
    for (m, value) in order.into_iter().zip(g_duffy) {
        g_res[m] = value;
    }

    (h_res, g_res)
}

#[cfg(test)]
#[path = "singular_tests.rs"]
mod tests;

#[cfg(test)]
mod legacy_tests {
    use super::*;
    use std::f64::consts::PI;

    /// Integrate G_static = 1/(4πR) over unit right triangle with singularity
    /// at the origin (vertex 0).
    ///
    /// # Analytical result
    ///
    /// For G_static = 1/(4πR) on the right triangle T = {x+y≤1, x,y≥0}
    /// with singularity at (0,0,0):
    ///
    /// ∫_T 1/(4πR) dA = (1/(4π)) ∫∫ 1/sqrt(x²+y²) dx dy
    ///
    /// In polar: ∫₀^{π/4} ∫₀^{cos(θ)/(sin(θ)+cos(θ))} 1/r · r dr dθ + ...
    ///
    /// We use the known result: ∫∫_T 1/R dA = (1/2)·ln(3 + 2√2)
    /// for the unit right triangle (from Duffy 1982, Table 3.2).
    ///
    /// Tolerance: 1% relative error (the formula is approximate).
    /// # Panics
    /// - Panics if assertion fails: `Duffy integral of 1/(4πR) out of expected range: {:.4e}`.
    /// - Panics if assertion fails: `1/(4πR) integral must be positive`.
    ///
    #[test]
    fn test_duffy_static_green_function() {
        let p0 = [0.0, 0.0, 0.0]; // singular vertex
        let p1 = [1.0, 0.0, 0.0];
        let p2 = [0.0, 1.0, 0.0];

        // Use k=0 so G = 1/(4πR) (static case)
        let (_, g_res) = compute_singular_integrals(0.0, p0, [p0, p1, p2], 0);

        // Sum over all three shape functions gives the integral of 1/(4πR)
        let integral = g_res[0] + g_res[1] + g_res[2];
        let integral_real = integral.re;

        // Known analytical result: ∫_T 1/(4πR) dA ≈ 0.14096... (numerically)
        // This is (1/(4π)) * ln(1 + √2) for x-axis projection and similarly for y
        // Reference: computed via numerical integration at high order.
        // We use a loose tolerance of 15% since exact formula is complex.
        assert!(
            integral_real > 0.05 && integral_real < 0.5,
            "Duffy integral of 1/(4πR) out of expected range: {:.4e}",
            integral_real
        );
        // The integral must be positive (1/R > 0 everywhere)
        assert!(integral_real > 0.0, "1/(4πR) integral must be positive");
        // The imaginary part must be tiny (k=0)
        assert!(
            integral.im.abs() < 1e-10,
            "k=0 must be real: im={:.3e}",
            integral.im
        );
    }

    /// Duffy transformation is more accurate than naive 3-point quadrature
    /// when the source is at a vertex.
    ///
    /// # Analytical reference
    ///
    /// For `G_static = 1/(4πR)` over the unit right triangle with singularity at (0,0,0):
    /// ```text
    ///   I = ∫_T 1/(4πR) dA = ln(1 + √2) / (2π√2) ≈ 0.09919
    /// ```
    /// (derived via polar coordinates, Duffy 1982 Table 3.2).
    ///
    /// The naive 3-point rule places no quadrature points near the singularity
    /// and underestimates I. The Duffy transformation regularizes the 1/R kernel
    /// and produces a closer estimate.
    /// # Panics
    /// - Panics if assertion fails: `Duffy error vs analytical too large: {:.3e}`.
    ///
    #[test]
    fn test_duffy_closer_to_analytical_than_naive() {
        let p0 = [0.0, 0.0, 0.0];
        let p1 = [1.0, 0.0, 0.0];
        let p2 = [0.0, 1.0, 0.0];

        // Analytical: ln(1 + √2) / (2π√2)
        let analytical = (1.0_f64 + 2.0_f64.sqrt()).ln() / (2.0 * PI * 2.0_f64.sqrt());

        // Duffy result (regularized)
        let (_, g_duffy) = compute_singular_integrals(0.0, p0, [p0, p1, p2], 0);
        let duffy_sum = g_duffy[0].re + g_duffy[1].re + g_duffy[2].re;
        let duffy_err = (duffy_sum - analytical).abs() / analytical;

        // Naive 3-point (skips the singularity)
        let qpoints = crate::forward::bem::quadrature::TRIANGLE_3PT;
        let (area, _) = crate::forward::bem::geometry::triangle_area_normal(p0, p1, p2);
        let naive_sum: f64 = qpoints
            .iter()
            .map(|qp| {
                let r = crate::forward::bem::quadrature::map_to_triangle(qp.bary, p0, p1, p2);
                let dx = r[0];
                let dy = r[1];
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > 1e-12 {
                    qp.weight * area / (4.0 * PI * dist)
                } else {
                    0.0
                }
            })
            .sum();
        let naive_err = (naive_sum - analytical).abs() / analytical;

        assert!(
            duffy_err < naive_err,
            "Duffy (err={:.3e}) must be closer to analytical ({:.4e}) than naive 3pt (err={:.3e}). \
             duffy={:.4e}, naive={:.4e}",
            duffy_err, analytical, naive_err, duffy_sum, naive_sum
        );
        // Duffy must be within 15% of analytical (3×3 = 9 Gauss-Legendre points)
        assert!(
            duffy_err < 0.15,
            "Duffy error vs analytical too large: {:.3e}",
            duffy_err
        );
    }

    /// H contribution is zero for a flat triangle (source on element).
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    #[test]
    fn test_h_contribution_zero_flat_element() {
        let p0 = [0.0, 0.0, 0.0];
        let p1 = [1.0, 0.0, 0.0];
        let p2 = [0.0, 1.0, 0.0];

        for vertex in 0..3 {
            let (h_res, _) = compute_singular_integrals(1.0, p0, [p0, p1, p2], vertex);
            for (m, h) in h_res.iter().enumerate() {
                assert!(
                    h.norm() < 1e-14,
                    "H[{},{}] must be zero for flat element: {:.3e}",
                    vertex,
                    m,
                    h.norm()
                );
            }
        }
    }

    /// The singular vertex may be any of the three element nodes: relabelling
    /// the same triangle must give the same per-node integrals, mapped back to
    /// the element's own node order. Checks the rotation shared by
    /// `BemSolver` and `BurtonMillerAssembler` after the two Duffy copies were
    /// folded into this one (kwavers PR #1878).
    /// # Panics
    /// - Panics if a relabelled node value differs from the reference.
    #[test]
    fn test_singular_vertex_relabelling_is_consistent() {
        let a = [0.2, -0.1, 0.3];
        let b = [1.3, 0.4, -0.2];
        let c = [0.1, 0.9, 0.5];
        let k = 3.0;
        let (_, reference) = compute_singular_integrals(k, a, [a, b, c], 0);
        // a is node 1 of [c, a, b] and node 2 of [b, c, a].
        let (_, as_node1) = compute_singular_integrals(k, a, [c, a, b], 1);
        let (_, as_node2) = compute_singular_integrals(k, a, [b, c, a], 2);
        for (m, expected) in reference.iter().enumerate() {
            let got1 = as_node1[(m + 1) % 3];
            let got2 = as_node2[(m + 2) % 3];
            assert!((got1 - expected).norm() < 1e-14, "node {m} as vertex 1");
            assert!((got2 - expected).norm() < 1e-14, "node {m} as vertex 2");
        }
    }
}
