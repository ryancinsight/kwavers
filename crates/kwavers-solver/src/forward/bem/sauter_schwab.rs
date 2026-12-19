//! Sauter–Schwab quadrature for singular Galerkin element pairs.
//!
//! A Galerkin boundary-element entry is a double integral
//! `∫_{τ_x} ∫_{τ_y} k(x, y) dA_y dA_x` over a test and a trial triangle. When
//! the two triangles touch, the kernel is singular on their intersection.
//! Sauter & Schwab split the four-dimensional domain into simplices on which
//! a Duffy-type change of variables
//! `(ξ, η₁, η₂, η₃) ∈ [0, 1]⁴ → (x̂, ŷ)` makes `ŷ − x̂` proportional to ξ (or
//! to ξη₁) and supplies a Jacobian that cancels the singularity, so a tensor
//! Gauss–Legendre rule on the cube converges exponentially for the single
//! layer (1/R) and the double layer on non-coplanar panels (≲ 1/R²).
//!
//! Both triangles are parametrised over the reference triangle
//! `τ̂ = {0 ≤ x̂₂ ≤ x̂₁ ≤ 1}`, `x = Q₀ + x̂₁ (Q₁ − Q₀) + x̂₂ (Q₂ − Q₁)`, with
//! the vertices ordered so that the shared vertex is `Q₀` (vertex-adjacent)
//! or the shared edge is `Q₀Q₁` in both triangles (edge-adjacent).
//!
//! | relation | sub-maps | Jacobian |
//! |---|---|---|
//! | coincident | 6 | ξ³η₁²η₂ |
//! | common edge | 5 | ξ³η₁² (first), ξ³η₁²η₂ (others) |
//! | common vertex | 2 | ξ³η₂ |
//!
//! # References
//!
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer,
//!   §5.2 (identical panels, common edge, common vertex).
//! - Erichsen, S. & Sauter, S.A. (1998). Efficient automatic quadrature in
//!   3-d Galerkin BEM. *Comput. Methods Appl. Mech. Eng.* 157:215–224.

use kwavers_core::error::KwaversResult;

use super::singular::UnitGaussLegendre;

/// One quadrature point of a reference pair rule: `x̂`, `ŷ` in `τ̂` and the
/// weight, which includes the Jacobian of the regularising map.
pub(crate) type PairPoint = ([f64; 2], [f64; 2], f64);

/// Reference pair rules for the three touching relations of two triangles.
#[derive(Debug, Clone)]
pub(crate) struct SauterSchwab {
    /// The same triangle twice.
    pub(crate) coincident: Vec<PairPoint>,
    /// Triangles sharing the edge `Q₀Q₁`.
    pub(crate) edge: Vec<PairPoint>,
    /// Triangles sharing the vertex `Q₀`.
    pub(crate) vertex: Vec<PairPoint>,
}

impl SauterSchwab {
    /// Rules from an `order`-point Gauss–Legendre rule in each of the four
    /// cube directions.
    ///
    /// # Errors
    /// Returns a numerical error if the Gauss–Legendre rule cannot be built.
    pub(crate) fn new(order: usize) -> KwaversResult<Self> {
        let rule = UnitGaussLegendre::new(order)?;
        let mut out = Self {
            coincident: Vec::new(),
            edge: Vec::new(),
            vertex: Vec::new(),
        };
        for &(xi, w0) in &rule.points {
            for &(e1, w1) in &rule.points {
                for &(e2, w2) in &rule.points {
                    for &(e3, w3) in &rule.points {
                        let w = w0 * w1 * w2 * w3;
                        push_coincident(&mut out.coincident, [xi, e1, e2, e3], w);
                        push_edge(&mut out.edge, [xi, e1, e2, e3], w);
                        push_vertex(&mut out.vertex, [xi, e1, e2, e3], w);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Sauter & Schwab (2011) §5.2, identical panels: the six simplices of `τ̂ × τ̂` around the
/// diagonal `x̂ = ŷ`.
fn push_coincident(out: &mut Vec<PairPoint>, [xi, e1, e2, e3]: [f64; 4], w: f64) {
    let jac = w * xi.powi(3) * e1 * e1 * e2;
    let a = [xi, xi * (1.0 - e1 + e1 * e2)];
    let b = [xi * (1.0 - e1 * e2 * e3), xi * (1.0 - e1)];
    let c = [xi, xi * e1 * (1.0 - e2 + e2 * e3)];
    let d = [xi * (1.0 - e1 * e2), xi * e1 * (1.0 - e2)];
    let e = [xi * (1.0 - e1 * e2 * e3), xi * e1 * (1.0 - e2 * e3)];
    let f = [xi, xi * e1 * (1.0 - e2)];
    out.extend([
        (a, b, jac),
        (b, a, jac),
        (c, d, jac),
        (d, c, jac),
        (e, f, jac),
        (f, e, jac),
    ]);
}

/// Sauter & Schwab (2011) §5.2, common edge: the common edge is `{(s, 0)}` in both
/// reference triangles.
fn push_edge(out: &mut Vec<PairPoint>, [xi, e1, e2, e3]: [f64; 4], w: f64) {
    let base = w * xi.powi(3) * e1 * e1;
    let rest = base * e2;
    out.extend([
        (
            [xi, xi * e1 * e3],
            [xi * (1.0 - e1 * e2), xi * e1 * (1.0 - e2)],
            base,
        ),
        (
            [xi, xi * e1],
            [xi * (1.0 - e1 * e2 * e3), xi * e1 * e2 * (1.0 - e3)],
            rest,
        ),
        (
            [xi * (1.0 - e1 * e2), xi * e1 * (1.0 - e2)],
            [xi, xi * e1 * e2 * e3],
            rest,
        ),
        (
            [xi * (1.0 - e1 * e2 * e3), xi * e1 * e2 * (1.0 - e3)],
            [xi, xi * e1],
            rest,
        ),
        (
            [xi * (1.0 - e1 * e2 * e3), xi * e1 * (1.0 - e2 * e3)],
            [xi, xi * e1 * e2],
            rest,
        ),
    ]);
}

/// Sauter & Schwab (2011) §5.2, common vertex: the common vertex is the origin of both
/// reference triangles.
fn push_vertex(out: &mut Vec<PairPoint>, [xi, e1, e2, e3]: [f64; 4], w: f64) {
    let jac = w * xi.powi(3) * e2;
    let near = [xi, xi * e1];
    let far = [xi * e2, xi * e2 * e3];
    out.extend([(near, far, jac), (far, near, jac)]);
}

/// Barycentric coordinates `(1 − x̂₁, x̂₁ − x̂₂, x̂₂)` of a reference point
/// with respect to `(Q₀, Q₁, Q₂)`.
#[inline]
pub(crate) fn reference_lambda(p: [f64; 2]) -> [f64; 3] {
    [1.0 - p[0], p[0] - p[1], p[1]]
}

#[cfg(test)]
#[path = "tests_sauter_schwab.rs"]
mod tests;
