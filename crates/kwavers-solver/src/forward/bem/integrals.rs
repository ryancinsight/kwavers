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
//! A symmetric Dunavant rule is accurate on a (sub-)triangle whose diameter
//! D is small against its distance d from x. A sub-triangle with D > η·d is split into its four midpoint children,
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
//! ## Rule degree from the wavelength
//!
//! The kernels also carry the factor e^{ikR}, which the degree-5 rule
//! integrates with an error growing like (k·D)⁶: a purely geometric test
//! left a far element pair at k·D = 2.4, under three elements per
//! wavelength, off by 3.3e-4 (kwavers #1911). Each admissible panel is
//! therefore integrated by the cheapest rule of `triangle_rules.rs` whose
//! degree resolves its phase spread k·D ([`Admissibility::at_wavenumber`]);
//! the panel is split for the wavelength only past the highest rule
//! (k·D > `MAX_RULE_PHASE` ≈ 10, about 0.6 elements per wavelength). The
//! 7-point rule's limit depends on the element's shape (1.155 on needles,
//! up to 1.296 on well-shaped triangles, `triangle_rules::seven_point_phase`);
//! callers that hold the element's `FlatTriangle` pass it
//! ([`Admissibility::for_element`]), others get it computed per integral. The
//! number of points of an element then grows like the rule size, about
//! (k·D)², instead of the 7·(k·D)² of splitting at a fixed k·D, and meshes
//! at Marburg's six elements per wavelength (k·h ≈ 1.05; Marburg 2002,
//! *J. Comput. Acoust.* 10(1):25–51) keep the 7-point rule.
//!
//! ## References
//!
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer, §5.
//! - Marburg, S. (2002). Six boundary elements per wavelength: is that
//!   enough? *J. Comput. Acoust.* 10(1):25–51.

use kwavers_math::fft::Complex64;

use super::geometry::{
    add, point_to_triangle_distance, scale, triangle_characteristic_length, FlatTriangle,
};
use super::quadrature::{integrate_shape_weighted, QuadPoint};
use super::triangle_rules::{
    rule_for_phase, seven_point_phase, MAX_RULE_PHASE, SEVEN_POINT_NEEDLE_PHASE,
};

/// Admissibility of a sub-triangle for a smooth rule, and the rule's degree.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Admissibility {
    /// Largest diameter/distance ratio integrated without splitting (η).
    pub(crate) ratio: f64,
    /// Deepest subdivision level.
    pub(crate) max_depth: usize,
    /// Wavenumber of the kernel's phase e^{ikR} (rad/m), 0 for a static
    /// kernel: the rule of a panel of diameter D resolves k·D
    /// (`triangle_rules.rs`).
    pub(crate) wavenumber: f64,
    /// Largest k·D of the 7-point rule on the element's shape
    /// (`FlatTriangle::seven_point_phase`); `None` computes it from the
    /// corners where it matters.
    pub(crate) seven_point_phase: Option<f64>,
}

impl Admissibility {
    /// η = ½ with up to 12 levels, for a static kernel.
    pub(crate) const STANDARD: Self = Self {
        ratio: 0.5,
        max_depth: 12,
        wavenumber: 0.0,
        seven_point_phase: None,
    };

    /// This admissibility for a kernel with the phase e^{ikR}.
    #[must_use]
    pub(crate) const fn at_wavenumber(self, k: f64) -> Self {
        Self {
            wavenumber: k,
            ..self
        }
    }

    /// This admissibility for the element `shape`, whose 7-point limit is
    /// then not recomputed per integral.
    #[must_use]
    pub(crate) const fn for_element(self, shape: &FlatTriangle) -> Self {
        Self {
            seven_point_phase: Some(shape.seven_point_phase),
            ..self
        }
    }

    /// Whether a sub-triangle of `diameter` at `distance` from the
    /// singularity, at subdivision `depth`, is split: it is too close for a
    /// smooth rule, or too wide for the highest rule.
    pub(crate) fn splits(&self, diameter: f64, distance: f64, depth: usize) -> bool {
        (diameter > self.ratio * distance || self.wavenumber * diameter > MAX_RULE_PHASE)
            && depth < self.max_depth
    }

    /// The rule for an admissible panel of `diameter`; a shape left unknown
    /// takes the 7-point rule only up to the needle limit.
    #[inline]
    pub(crate) fn rule(&self, diameter: f64) -> &'static [QuadPoint] {
        let seven_point = self.seven_point_phase.unwrap_or(SEVEN_POINT_NEEDLE_PHASE);
        rule_for_phase(self.wavenumber * diameter, seven_point)
    }

    /// This admissibility with the 7-point limit of the element with
    /// corners `nodes` and diameter `diameter` filled in where it is unknown
    /// and can matter (an element no wider than the needle limit has no
    /// panel past it).
    fn with_shape_of(self, nodes: [[f64; 3]; 3], diameter: f64) -> Self {
        match self.seven_point_phase {
            None if self.wavenumber * diameter > SEVEN_POINT_NEEDLE_PHASE => Self {
                seven_point_phase: Some(seven_point_phase(nodes)),
                ..self
            },
            _ => self,
        }
    }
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
    kernel: F,
    nodes: [[f64; 3]; 3],
    x: [f64; 3],
    admissibility: Admissibility,
) -> [[Complex64; 3]; K]
where
    F: FnMut([f64; 3]) -> [Complex64; K],
{
    panel_moments(
        kernel,
        nodes,
        |[c0, c1, c2]| point_to_triangle_distance(x, c0, c1, c2),
        admissibility,
    )
}

/// [`element_moments`] with the distance of a sub-triangle (given by its
/// corners) from the singularity supplied by the caller: the outer
/// integral of a Galerkin pair measures it from the other element.
pub(crate) fn panel_moments<const K: usize, F, D>(
    mut kernel: F,
    nodes: [[f64; 3]; 3],
    mut distance_to: D,
    admissibility: Admissibility,
) -> [[Complex64; 3]; K]
where
    F: FnMut([f64; 3]) -> [Complex64; K],
    D: FnMut([[f64; 3]; 3]) -> f64,
{
    let root_diameter = triangle_characteristic_length(nodes[0], nodes[1], nodes[2]);
    // Midpoint children are similar to the element, so they share its limit.
    let admissibility = admissibility.with_shape_of(nodes, root_diameter);
    if !admissibility.splits(root_diameter, distance_to(nodes), 0) {
        // The whole element is admissible: one rule, no panel stack.
        let rule = admissibility.rule(root_diameter);
        return integrate_shape_weighted(&mut kernel, nodes, rule);
    }
    let mut out = [[Complex64::ZERO; 3]; K];
    let mut stack = Vec::with_capacity(16);
    split(
        &Panel {
            corners: nodes,
            lambdas: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            depth: 0,
        },
        &mut stack,
    );
    while let Some(panel) = stack.pop() {
        let [c0, c1, c2] = panel.corners;
        let diameter = triangle_characteristic_length(c0, c1, c2);
        let distance = distance_to(panel.corners);
        if admissibility.splits(diameter, distance, panel.depth) {
            split(&panel, &mut stack);
            continue;
        }
        // Moments in the panel's own barycentrics, mapped to the parent's:
        // λ_parent = Σ_j λ_panel,j · λ_parent(corner j) (affine).
        let rule = admissibility.rule(diameter);
        let panel_moments = integrate_shape_weighted(&mut kernel, panel.corners, rule);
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
