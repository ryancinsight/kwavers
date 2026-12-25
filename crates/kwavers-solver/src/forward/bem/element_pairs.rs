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
//! The outer rule splits a test sub-triangle whose diameter exceeds η times
//! a lower bound of its distance from τ_y (Sauter & Schwab 2011, §5.3), so
//! close but disjoint pairs keep the accuracy of far ones. Both rules take
//! the degree that resolves the phase k·D of their panel
//! (`triangle_rules.rs`), so far pairs at high k·h do too. A pair whose two
//! elements are admissible whole (most of them) is integrated by the tensor
//! product of the two rules directly.

use kwavers_math::fft::Complex64;

use super::geometry::{add, norm_sq, point_to_triangle_distance, scale, sub, FlatTriangle};
use super::green::green_helmholtz;
use super::integrals::{element_moments, panel_moments, Admissibility};
use super::kernels::{layer_kernels, ADJOINT, DOUBLE, SINGLE};
use super::quadrature::{map_to_triangle, QuadPoint};
use super::sauter_schwab::{reference_lambda, PairPoint, SauterSchwab};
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
    rules: &SauterSchwab,
) -> PairMoments {
    match relation {
        PairRelation::Coincident { x, y } => {
            singular_moments(k, test, trial, (x, y), &rules.coincident, true)
        }
        PairRelation::Edge { x, y } => singular_moments(k, test, trial, (x, y), &rules.edge, false),
        PairRelation::Vertex { x, y } => {
            singular_moments(k, test, trial, (x, y), &rules.vertex, false)
        }
        PairRelation::Disjoint => disjoint_moments(k, test, trial),
    }
}

/// A flat triangle with its vertices reordered for a reference pair rule.
struct Ordered {
    origin: [f64; 3],
    first: [f64; 3],
    second: [f64; 3],
    twice_area: f64,
    normal: [f64; 3],
}

impl Ordered {
    fn new(triangle: &FlatTriangle, order: [usize; 3]) -> Self {
        let q = order.map(|i| triangle.corners[i]);
        Self {
            origin: q[0],
            first: sub(q[1], q[0]),
            second: sub(q[2], q[1]),
            twice_area: 2.0 * triangle.area,
            normal: triangle.normal,
        }
    }

    #[inline]
    fn point(&self, p: [f64; 2]) -> [f64; 3] {
        add(
            self.origin,
            add(scale(self.first, p[0]), scale(self.second, p[1])),
        )
    }
}

/// Sauter–Schwab pair moments. `flat_self`: the pair is one flat triangle,
/// on which K and K' vanish identically and are not evaluated.
fn singular_moments(
    k: f64,
    test: &FlatTriangle,
    trial: &FlatTriangle,
    (x_order, y_order): ([usize; 3], [usize; 3]),
    rule: &[PairPoint],
    flat_self: bool,
) -> PairMoments {
    let tx = Ordered::new(test, x_order);
    let ty = Ordered::new(trial, y_order);
    let scale_area = tx.twice_area * ty.twice_area;
    let mut out = [[[Complex64::ZERO; 3]; 3]; 3];
    for &(xh, yh, w) in rule {
        let (x, y) = (tx.point(xh), ty.point(yh));
        let values = if flat_self {
            [green_helmholtz(k, x, y).0, Complex64::ZERO, Complex64::ZERO]
        } else {
            layer_kernels(k, x, tx.normal, y, ty.normal)
        };
        let (lx, ly) = (reference_lambda(xh), reference_lambda(yh));
        let weight = w * scale_area;
        for (c, value) in values.into_iter().enumerate() {
            if flat_self && c != SINGLE {
                break;
            }
            let v = value * weight;
            for (a, &la) in lx.iter().enumerate() {
                let va = v * la;
                for (b, &lb) in ly.iter().enumerate() {
                    out[c][x_order[a]][y_order[b]] += va * lb;
                }
            }
        }
    }
    out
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
