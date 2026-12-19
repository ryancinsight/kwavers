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
//! The test is also wavelength-aware: the kernels carry the factor e^{ikR},
//! which the degree-5 rule integrates with an error growing like (k·D)⁶, so
//! a sub-triangle wider than [`MAX_PANEL_KD`]/k is split however far it is
//! from x ([`Admissibility::at_wavenumber`]). A purely geometric test leaves
//! a far element pair at k·D = 2.4, under three elements per wavelength,
//! off by 1.7e-4 (kwavers #1911); bounding the panel size by the wavelength
//! is the quadrature counterpart of the elements-per-wavelength rule for the
//! mesh (Marburg 2002, *J. Comput. Acoust.* 10(1):25–51).
//!
//! The 1/R³ hypersingular kernel needs this most: a fixed rule on a neighbour
//! element of a collocation point at distance ~h/6 leaves an O(1/h) relative
//! error in T, which no mesh refinement removes.
//!
//! ## References
//!
//! - Dunavant, D.A. (1985). *Int. J. Numer. Methods Eng.* 21(6):1129–1148.
//! - Sauter, S.A. & Schwab, C. (2011). *Boundary Element Methods*. Springer, §5.
//! - Marburg, S. (2002). Six boundary elements per wavelength: is that
//!   enough? *J. Comput. Acoust.* 10(1):25–51.

use kwavers_math::fft::Complex64;

use super::geometry::{add, point_to_triangle_distance, scale, triangle_characteristic_length};
use super::quadrature::{integrate_shape_weighted, TRIANGLE_7PT};

/// Largest k·D of a sub-triangle integrated by the 7-point rule without
/// splitting: the rule's error on e^{ikR} then stays below about 1e-7 of
/// the moment for well-separated panels (`tests_element_pairs.rs`).
pub(crate) const MAX_PANEL_KD: f64 = 1.0;

/// Admissibility of a sub-triangle for the fixed 7-point rule.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Admissibility {
    /// Largest diameter/distance ratio integrated without splitting (η).
    pub(crate) ratio: f64,
    /// Deepest subdivision level.
    pub(crate) max_depth: usize,
    /// Largest diameter integrated without splitting, whatever the distance
    /// (m): [`MAX_PANEL_KD`]/k for an oscillating kernel, ∞ for a static one.
    pub(crate) max_diameter: f64,
}

impl Admissibility {
    /// η = ½ with up to 12 levels, no wavelength bound.
    pub(crate) const STANDARD: Self = Self {
        ratio: 0.5,
        max_depth: 12,
        max_diameter: f64::INFINITY,
    };

    /// This admissibility with sub-triangles no wider than [`MAX_PANEL_KD`]/k
    /// (unchanged for k = 0).
    #[must_use]
    pub(crate) fn at_wavenumber(self, k: f64) -> Self {
        let max_diameter = if k > 0.0 {
            MAX_PANEL_KD / k
        } else {
            f64::INFINITY
        };
        Self {
            max_diameter,
            ..self
        }
    }

    /// Whether a sub-triangle of `diameter` at `distance` from the
    /// singularity, at subdivision `depth`, is split.
    fn splits(&self, diameter: f64, distance: f64, depth: usize) -> bool {
        (diameter > self.ratio * distance || diameter > self.max_diameter) && depth < self.max_depth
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
    let mut out = [[Complex64::ZERO; 3]; K];
    let mut stack = vec![Panel {
        corners: nodes,
        lambdas: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        depth: 0,
    }];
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
