//! Double integrals over a test and a trial triangle for Galerkin assembly.
//!
//! For a test element τ_x and a trial element τ_y (flat, with constant
//! normals n_x, n_y) this module returns the barycentric pair moments
//! ```text
//!   M_c[a][b] = ∫_{τ_x} ∫_{τ_y} λ_a(x) λ_b(y) k_c(x, y) dA_y dA_x
//! ```
//! of the layer kernels `[S, K, K']` from `kernels.rs`.
//!
//! | relation | method |
//! |---|---|
//! | same triangle | Sauter–Schwab, identical panels; K = K' = 0 exactly ((y − x)·n = 0 on a flat panel) |
//! | common edge | Sauter–Schwab, common edge |
//! | common vertex | Sauter–Schwab, common vertex |
//! | disjoint | adaptive outer rule on τ_x around the adaptive inner rule of `integrals.rs` |
//!
//! Touching pairs with a needle-shaped element, and edge pairs folded to a
//! wedge sharper than a right angle, take graded angular boxes
//! (`sauter_schwab_graded.rs`).
//!
//! The outer rule splits a test sub-triangle whose diameter exceeds η times
//! a lower bound of its distance from τ_y (Sauter & Schwab 2011, §5.3), so
//! close but disjoint pairs keep the accuracy of far ones. Both rules take
//! the degree that resolves the phase k·D of their panel
//! (`triangle_rules.rs`), so far pairs at high k·h do too. A pair whose two
//! elements are admissible whole (most of them) is integrated by the tensor
//! product of the two rules directly.

use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_math::fft::Complex64;

use super::geometry::{add, dot, norm_sq, point_to_triangle_distance, scale, sub, FlatTriangle};
use super::integrals::{element_moments, panel_moments, Admissibility};
use super::kernels::{layer_kernels, ADJOINT, DOUBLE, SINGLE};
use super::quadrature::{map_to_triangle, QuadPoint};
use super::sauter_schwab::{radial_moments, PairPoint, PairRules, Touch};
use super::sauter_schwab_graded::{
    add_statics, graded_points, grading, spread_exceeds, Grading, Statics,
};
use super::triangle_rules::MAX_RULE_POINTS;

/// Pair moments of `[S, K, K']`, indexed `[kernel][test node][trial node]`.
pub(crate) type PairMoments = [[[Complex64; 3]; 3]; 3];

/// Admissibility of a test sub-triangle for the outer rule.
const OUTER: Admissibility = Admissibility {
    ratio: 0.5,
    max_depth: 6,
    ..Admissibility::STANDARD
};

/// How two triangles of a mesh touch, with the local vertex orders that put
/// the shared vertices first (see `sauter_schwab.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairRelation {
    /// The same three vertices.
    Coincident { x: [usize; 3], y: [usize; 3] },
    /// One common edge (local positions 0 and 1 of both orders).
    Edge { x: [usize; 3], y: [usize; 3] },
    /// One common vertex (local position 0 of both orders).
    Vertex { x: [usize; 3], y: [usize; 3] },
    /// No common vertex.
    Disjoint,
}

impl PairRelation {
    /// Classify two elements by their vertex indices.
    pub(crate) fn of(test: [usize; 3], trial: [usize; 3]) -> Self {
        let mut shared = [(0usize, 0usize); 3];
        let mut count = 0;
        for (a, va) in test.iter().enumerate() {
            if let Some(b) = trial.iter().position(|vb| vb == va) {
                shared[count] = (a, b);
                count += 1;
            }
        }
        let complete = |fixed: &[(usize, usize)]| {
            let mut x = [0; 3];
            let mut y = [0; 3];
            for (slot, &(a, b)) in fixed.iter().enumerate() {
                x[slot] = a;
                y[slot] = b;
            }
            let fill = |order: &mut [usize; 3]| {
                let mut slot = fixed.len();
                for local in 0..3 {
                    if !order[..fixed.len()].contains(&local) {
                        order[slot] = local;
                        slot += 1;
                    }
                }
            };
            fill(&mut x);
            fill(&mut y);
            (x, y)
        };
        match count {
            3 => {
                let (x, y) = complete(&shared);
                Self::Coincident { x, y }
            }
            2 => {
                let (x, y) = complete(&shared[..2]);
                Self::Edge { x, y }
            }
            1 => {
                let (x, y) = complete(&shared[..1]);
                Self::Vertex { x, y }
            }
            _ => Self::Disjoint,
        }
    }
}

/// `[S, K, K']` pair moments of the test element `test` and the trial
/// element `trial`, which touch as `relation` says.
pub(crate) fn pair_moments(
    k: f64,
    test: &FlatTriangle,
    trial: &FlatTriangle,
    relation: PairRelation,
    rules: PairRules<'_>,
) -> PairMoments {
    let (touch, orders) = match relation {
        PairRelation::Coincident { x, y } => (Touch::Coincident, (x, y)),
        PairRelation::Edge { x, y } => (Touch::Edge, (x, y)),
        PairRelation::Vertex { x, y } => (Touch::Vertex, (x, y)),
        PairRelation::Disjoint => return disjoint_moments(k, test, trial),
    };
    let flat_self = touch == Touch::Coincident;
    let (tx, ty) = (Ordered::new(test, orders.0), Ordered::new(trial, orders.1));
    let chord = |x, y| sub(ty.offset(y), tx.offset(x));
    let normals = [test.normal, trial.normal];
    match grading(test, trial, touch, orders) {
        Grading::Plain => {
            return singular_moments(k, test, trial, orders, rules.order.points(touch), flat_self).0
        }
        Grading::Checked(tolerance) => {
            let (moments, statics) =
                singular_moments(k, test, trial, orders, rules.order.points(touch), flat_self);
            if !spread_exceeds(touch, rules.grading, &chord, normals, statics, tolerance) {
                return moments;
            }
        }
        Grading::Graded => {}
    }
    let points = graded_points(touch, k, rules, chord, normals);
    singular_moments(k, test, trial, orders, &points, flat_self).0
}

/// A flat triangle with its vertices reordered for a reference pair rule.
struct Ordered {
    first: [f64; 3],
    second: [f64; 3],
    twice_area: f64,
}

impl Ordered {
    fn new(triangle: &FlatTriangle, order: [usize; 3]) -> Self {
        let q = order.map(|i| triangle.corners[i]);
        Self {
            first: sub(q[1], q[0]),
            second: sub(q[2], q[1]),
            twice_area: 2.0 * triangle.area,
        }
    }

    /// `x − Q₀` at the reference point `p`.
    #[inline]
    fn offset(&self, p: [f64; 2]) -> [f64; 3] {
        add(scale(self.first, p[0]), scale(self.second, p[1]))
    }
}

/// Sauter–Schwab pair moments on the angular points `rule`, the radial
/// direction integrated in closed form (`sauter_schwab.rs`), and the rule's
/// static totals (`sauter_schwab_graded.rs`; empty on one flat triangle).
/// `flat_self`: the pair is one flat triangle, on which K and K' vanish
/// identically and are not evaluated.
fn singular_moments(
    k: f64,
    test: &FlatTriangle,
    trial: &FlatTriangle,
    (x_order, y_order): ([usize; 3], [usize; 3]),
    rule: &[PairPoint],
    flat_self: bool,
) -> (PairMoments, Statics) {
    let tx = Ordered::new(test, x_order);
    let ty = Ordered::new(trial, y_order);
    let scale_area = tx.twice_area * ty.twice_area / FOUR_PI;
    let (n_x, n_y) = (test.normal, trial.normal);
    // Moments in the local vertex orders, permuted once at the end.
    let mut local = [[[Complex64::ZERO; 3]; 3]; 3];
    let mut statics: Statics = ([0.0; 3], [0.0; 3]);
    // 1/κ = 1/(kρ); infinite at k = 0, where κ stays below the series limit.
    let inverse_k = 1.0 / k;
    for &(alpha, beta, w) in rule {
        let d = sub(ty.offset(beta), tx.offset(alpha));
        let rho = norm_sq(d).sqrt();
        if rho == 0.0 {
            continue;
        }
        let kappa = k * rho;
        let inverse = 1.0 / rho;
        let i = radial_moments(kappa, inverse * inverse_k);
        // λ_a(ξα) = δ_{a0} + ξ q_a(α).
        let (qx, qy) = (slope(alpha), slope(beta));
        let weight = w * scale_area * inverse;
        let single = [i[1], i[2], i[3]].map(|m| m * weight);
        add_shape_moments(&mut local[SINGLE], single, qx, qy);
        if !flat_self {
            let ik = Complex64::new(0.0, kappa);
            let layer = weight * inverse * inverse;
            let m = [0, 1, 2].map(|j| ik * i[j + 1] - i[j]);
            let (dy, dx) = (dot(d, n_y), dot(d, n_x));
            add_statics(&mut statics, w, inverse, [dy, dx]);
            let (cy, cx) = (layer * dy, -layer * dx);
            add_shape_moments(&mut local[DOUBLE], m.map(|v| v * cy), qx, qy);
            add_shape_moments(&mut local[ADJOINT], m.map(|v| v * cx), qx, qy);
        }
    }
    let mut out = [[[Complex64::ZERO; 3]; 3]; 3];
    for (block, part) in out.iter_mut().zip(&local) {
        for (a, row) in part.iter().enumerate() {
            for (b, &v) in row.iter().enumerate() {
                block[x_order[a]][y_order[b]] = v;
            }
        }
    }
    (out, statics)
}

/// The slopes `q` of the barycentric coordinates along a reference
/// direction `p`: `λ(ξp) = (1, 0, 0) + ξ q`.
#[inline]
fn slope(p: [f64; 2]) -> [f64; 3] {
    [-p[0], p[0] - p[1], p[1]]
}

/// Add `∫₀¹ λ_a(ξα) λ_b(ξβ) f(ξ) dξ` for every a, b, given the moments
/// `m_j = ∫₀¹ ξ^j f(ξ) dξ` (j = 0, 1, 2) and the slopes `qx`, `qy`:
/// `δ_{a0}δ_{b0} m₀ + (δ_{a0} qy_b + δ_{b0} qx_a) m₁ + qx_a qy_b m₂`.
#[inline]
fn add_shape_moments(
    block: &mut [[Complex64; 3]; 3],
    m: [Complex64; 3],
    qx: [f64; 3],
    qy: [f64; 3],
) {
    for (a, row) in block.iter_mut().enumerate() {
        let mut along = m[2] * qx[a];
        let mut first = m[1] * qx[a];
        if a == 0 {
            along += m[1];
            first += m[0];
        }
        for (entry, &q) in row.iter_mut().zip(&qy) {
            *entry += along * q;
        }
        row[0] += first;
    }
}

/// Pair moments of disjoint triangles: adaptive outer rule over the test
/// element, adaptive inner rule over the trial element at every outer point.
fn disjoint_moments(k: f64, test: &FlatTriangle, trial: &FlatTriangle) -> PairMoments {
    let (outer_rule, inner_rule) = (
        OUTER.at_wavenumber(k).for_element(test),
        Admissibility::STANDARD.at_wavenumber(k).for_element(trial),
    );
    let separation = separation_lower_bound(test.corners, trial.corners);
    // Every outer point is at least `separation` from the trial element, so
    // neither rule splits anywhere when both elements pass at the top level.
    if !outer_rule.splits(test.diameter, separation, 0)
        && !inner_rule.splits(trial.diameter, separation, 0)
    {
        return tensor_moments(
            k,
            test,
            trial,
            outer_rule.rule(test.diameter),
            inner_rule.rule(trial.diameter),
        );
    }
    let (n_x, n_y, y_nodes) = (test.normal, trial.normal, trial.corners);
    let outer: [[Complex64; 3]; 9] = panel_moments(
        |x| {
            let inner: [[Complex64; 3]; 3] =
                element_moments(|y| layer_kernels(k, x, n_x, y, n_y), y_nodes, x, inner_rule);
            let mut flat = [Complex64::ZERO; 9];
            for (c, row) in inner.iter().enumerate() {
                flat[3 * c..3 * c + 3].copy_from_slice(row);
            }
            flat
        },
        test.corners,
        |corners| separation_lower_bound(corners, y_nodes),
        outer_rule,
    );
    let mut out = [[[Complex64::ZERO; 3]; 3]; 3];
    for c in [SINGLE, DOUBLE, ADJOINT] {
        for b in 0..3 {
            for a in 0..3 {
                out[c][a][b] = outer[3 * c + b][a];
            }
        }
    }
    out
}

/// Pair moments of two well-separated elements by the tensor product of the
/// rule `outer` on the test element and `inner` on the trial element:
/// `M_c[a][b] = A_x A_y Σ_i Σ_j w_i w_j λ_a(x_i) λ_b(y_j) k_c(x_i, y_j)`.
fn tensor_moments(
    k: f64,
    test: &FlatTriangle,
    trial: &FlatTriangle,
    outer: &[QuadPoint],
    inner: &[QuadPoint],
) -> PairMoments {
    let [p0, p1, p2] = trial.corners;
    let mut ys = [[0.0; 3]; MAX_RULE_POINTS];
    for (y, q) in ys.iter_mut().zip(inner) {
        *y = map_to_triangle(q.bary, p0, p1, p2);
    }
    let [q0, q1, q2] = test.corners;
    let area = test.area * trial.area;
    let mut out = [[[Complex64::ZERO; 3]; 3]; 3];
    for qx in outer {
        let x = map_to_triangle(qx.bary, q0, q1, q2);
        // Inner moments [kernel][trial node] at x.
        let mut row = [[Complex64::ZERO; 3]; 3];
        for (y, qy) in ys.iter().zip(inner) {
            let values = layer_kernels(k, x, test.normal, *y, trial.normal);
            for (acc, value) in row.iter_mut().zip(values) {
                let v = value * qy.weight;
                for (node, &l) in acc.iter_mut().zip(&qy.bary) {
                    *node += v * l;
                }
            }
        }
        let w = qx.weight * area;
        for (block, acc) in out.iter_mut().zip(&row) {
            for (block_row, &la) in block.iter_mut().zip(&qx.bary) {
                for (entry, &v) in block_row.iter_mut().zip(acc) {
                    *entry += v * (w * la);
                }
            }
        }
    }
    out
}

/// A lower bound of the distance between a sub-triangle and a triangle:
/// the distance from the sub-triangle's centroid less its circumradius
/// about the centroid (triangle inequality).
fn separation_lower_bound(corners: [[f64; 3]; 3], other: [[f64; 3]; 3]) -> f64 {
    let centroid = scale(add(corners[0], add(corners[1], corners[2])), 1.0 / 3.0);
    let radius = corners
        .iter()
        .map(|&c| norm_sq(sub(c, centroid)).sqrt())
        .fold(0.0, f64::max);
    (point_to_triangle_distance(centroid, other[0], other[1], other[2]) - radius).max(0.0)
}

#[cfg(test)]
#[path = "tests_element_pairs.rs"]
mod tests;
#[cfg(test)]
#[path = "tests_touching_pairs.rs"]
mod touching_tests;
