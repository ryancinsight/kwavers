use super::*;
use crate::forward::bem::geometry::{dot, triangle_area_normal};
use std::f64::consts::PI;

/// ∫ over the triangle (c, a, b) of 1/|y − c| dA in closed form: with d the
/// distance from c to the line ab and φ the angle from the foot of the
/// perpendicular, ∫ d/cos φ dφ = d·[ln(sec φ + tan φ)] (polar coordinates).
fn inverse_distance_closed_form(c: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let len = dot(ab, ab).sqrt();
    let dir = [ab[0] / len, ab[1] / len, ab[2] / len];
    let s_a = dot(sub(a, c), dir);
    let s_b = dot(sub(b, c), dir);
    let perp = sub(sub(a, c), [dir[0] * s_a, dir[1] * s_a, dir[2] * s_a]);
    let d = dot(perp, perp).sqrt();
    let primitive = |s: f64| (s / d).asinh();
    d * (primitive(s_b) - primitive(s_a))
}

/// Vertex apex: ∫_T 1/(4πR) over the unit right triangle from its right-angle
/// corner is ln(1 + √2)/(2√2·π) (polar coordinates, ρ̂ = 1/(cos θ + sin θ)).
/// The 3×3 rule this replaced was only checked to 15 %.
#[test]
fn vertex_apex_matches_closed_form() {
    let nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let rule = UnitGaussLegendre::new(8).unwrap();
    let [m] = duffy_moments(
        |y| [Complex64::new(1.0 / (4.0 * PI * dot(y, y).sqrt()), 0.0)],
        nodes,
        ApexLocation::Vertex(0),
        &rule,
    );
    let total: Complex64 = m.iter().sum();
    let exact = (1.0 + 2.0f64.sqrt()).ln() / (2.0 * 2.0f64.sqrt() * PI);
    assert!(
        (total.re - exact).abs() < 1e-10 * exact,
        "{} vs {exact}",
        total.re
    );
}

/// Interior apex: the three sub-triangles reproduce the closed-form 1/R
/// integral, the area, and the first moments ∫λ_m = A/3.
#[test]
fn interior_apex_matches_closed_form_and_moments() {
    let nodes = [[0.3, -0.2, 0.1], [1.4, 0.2, -0.3], [0.1, 1.1, 0.6]];
    let lx = [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0];
    let x = [0, 1, 2].iter().fold([0.0; 3], |acc, &m| {
        [
            acc[0] + lx[m] * nodes[m][0],
            acc[1] + lx[m] * nodes[m][1],
            acc[2] + lx[m] * nodes[m][2],
        ]
    });
    let rule = UnitGaussLegendre::new(10).unwrap();
    let [inv_r, one] = duffy_moments(
        |y| {
            let r = dot(sub(y, x), sub(y, x)).sqrt();
            [Complex64::new(1.0 / r, 0.0), Complex64::new(1.0, 0.0)]
        },
        nodes,
        ApexLocation::Interior(x),
        &rule,
    );
    let exact: f64 = (0..3)
        .map(|i| inverse_distance_closed_form(x, nodes[i], nodes[(i + 1) % 3]))
        .sum();
    let total: f64 = inv_r.iter().map(|v| v.re).sum();
    assert!((total - exact).abs() < 1e-10 * exact, "{total} vs {exact}");
    let (area, _) = triangle_area_normal(nodes[0], nodes[1], nodes[2]);
    for m in one {
        assert!(
            (m.re - area / 3.0).abs() < 1e-9 * area,
            "{} vs {}",
            m.re,
            area / 3.0
        );
    }
}

/// Relabelling the element so the singular vertex has another local index
/// gives the same per-node moments in the element's own node order.
#[test]
fn vertex_relabelling_is_consistent() {
    let (a, b, c) = ([0.2, -0.1, 0.3], [1.3, 0.4, -0.2], [0.1, 0.9, 0.5]);
    let rule = UnitGaussLegendre::new(6).unwrap();
    let kernel = |y: [f64; 3]| {
        let r = dot(sub(y, a), sub(y, a)).sqrt();
        [Complex64::new(0.0, 3.0 * r).exp() / r]
    };
    let [reference] = duffy_moments(kernel, [a, b, c], ApexLocation::Vertex(0), &rule);
    let [as1] = duffy_moments(kernel, [c, a, b], ApexLocation::Vertex(1), &rule);
    let [as2] = duffy_moments(kernel, [b, c, a], ApexLocation::Vertex(2), &rule);
    for (m, expected) in reference.iter().enumerate() {
        assert!((as1[(m + 1) % 3] - expected).norm() < 1e-13);
        assert!((as2[(m + 2) % 3] - expected).norm() < 1e-13);
    }
}
