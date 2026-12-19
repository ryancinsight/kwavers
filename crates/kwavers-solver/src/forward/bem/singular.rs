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

use super::geometry::{barycentric_coords, cross, dot, norm_sq, sub};
use super::triangle_rules::gauss_legendre_order;

/// Least Gauss–Legendre order of the Duffy rule on each singular
/// sub-triangle.
pub(crate) const DUFFY_ORDER: usize = 8;
/// Least Gauss–Legendre order of the finite-part rule (`hypersingular.rs`),
/// which also integrates S and the weakly singular part of T on the self
/// element of discontinuous collocation.
pub(crate) const FINITE_PART_ORDER: usize = 16;
/// Highest order either rule is raised to: ε(63, k·D) meets the tolerance
/// up to k·D ≈ 78.
pub(crate) const MAX_SINGULAR_ORDER: usize = 32;

/// Orders `[Duffy, finite part]` of the singular rules for elements up to
/// the phase spread `phase` = k·D_max.
///
/// In Duffy coordinates the kernel times the Jacobian is smooth and the
/// radial direction carries R = u·|e(t) − c| ≤ D, so the phase e^{ikR}
/// spreads by up to k·D over u ∈ [0, 1] (the angular panels are at most
/// π/8 wide). Each rule takes the lowest order, from its least order up,
/// that meets the phase model of `triangle_rules.rs`: the Duffy rule stays
/// at order 8 up to k·D ≈ 11.5 and the finite-part rule at 16 up to
/// k·D ≈ 33, and both rise past that, where the fixed orders lost accuracy
/// (kwavers #1916). Past k·D ≈ 78 both stay at [`MAX_SINGULAR_ORDER`] and a
/// warning is logged.
#[must_use]
pub(crate) fn singular_orders(phase: f64) -> [usize; 2] {
    if gauss_legendre_order(phase, DUFFY_ORDER..=MAX_SINGULAR_ORDER).is_none() {
        tracing::warn!(
            phase,
            max_order = MAX_SINGULAR_ORDER,
            "BEM: elements with k·D up to {phase:.1} exceed the singular rules' accuracy limit; \
             refine the mesh"
        );
    }
    [DUFFY_ORDER, FINITE_PART_ORDER].map(|least| {
        gauss_legendre_order(phase, least..=MAX_SINGULAR_ORDER).unwrap_or(MAX_SINGULAR_ORDER)
    })
}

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

#[cfg(test)]
#[path = "singular_tests.rs"]
mod tests;
