use super::*;
use crate::forward::bem::geometry::{add, cross, dot, scale, sub, triangle_characteristic_length};
use crate::forward::bem::integrals::{element_moments, Admissibility};
use crate::forward::bem::quadrature::{integrate_shape_weighted, TRIANGLE_7PT};
use kwavers_math::fft::Complex64;

const DEGREES: [usize; 6] = [5, 6, 8, 10, 12, 14];

/// ∫_T λ₁^a λ₂^b dA / A = 2·a!·b!/(a + b + 2)! (area-coordinate integral,
/// Zienkiewicz & Taylor, *The Finite Element Method*).
fn monomial_mean(a: u32, b: u32) -> f64 {
    let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
    2.0 * factorial(a) * factorial(b) / factorial(a + b + 2)
}

/// Every rule integrates every monomial of its degree exactly, has positive
/// weights summing to 1 and interior points (Dunavant 1985, Table I).
#[test]
fn rules_are_exact_to_their_degree() {
    for (&degree, &(_, rule)) in DEGREES.iter().zip(&LADDER) {
        let total: f64 = rule.iter().map(|q| q.weight).sum();
        assert!((total - 1.0).abs() < 1e-14, "degree {degree}: Σw = {total}");
        for q in rule {
            assert!(q.weight > 0.0, "degree {degree}: weight {}", q.weight);
            assert!(q.bary.iter().all(|&l| l > 0.0), "degree {degree}");
            assert!((q.bary.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        }
        for a in 0..=degree as u32 {
            for b in 0..=(degree as u32 - a) {
                let got: f64 = rule
                    .iter()
                    .map(|q| q.weight * q.bary[0].powi(a as i32) * q.bary[1].powi(b as i32))
                    .sum();
                let exact = monomial_mean(a, b);
                assert!(
                    (got - exact).abs() < 1e-14 * exact.max(1e-3),
                    "degree {degree}, λ₁^{a} λ₂^{b}: {got:e} vs {exact:e}"
                );
            }
        }
    }
}

/// The ladder's phase limits are the error model's (the 7-point rung's at
/// half the tolerance), and the chosen rule grows with the phase.
#[test]
fn ladder_follows_the_error_model() {
    for (&degree, &(limit, _)) in DEGREES.iter().zip(&LADDER) {
        let tolerance = if degree == 5 {
            0.5 * PHASE_TOLERANCE
        } else {
            PHASE_TOLERANCE
        };
        let model = max_phase(degree, tolerance);
        assert!(
            (limit - model).abs() < 1e-6 * model,
            "{degree}: {limit} vs {model}"
        );
    }
    assert_eq!(rule_for_phase(0.0, SEVEN_POINT_NEEDLE_PHASE).len(), 7);
    assert_eq!(rule_for_phase(2.4, SEVEN_POINT_NEEDLE_PHASE).len(), 16);
    assert_eq!(
        rule_for_phase(MAX_RULE_PHASE, SEVEN_POINT_NEEDLE_PHASE).len(),
        MAX_RULE_POINTS
    );
    assert_eq!(
        rule_for_phase(1e3, SEVEN_POINT_NEEDLE_PHASE).len(),
        MAX_RULE_POINTS
    );
}

/// Triangles of every shape a mesh may hold: the skewed test triangle,
/// equilateral, right, obtuse (120°), and right-angled needles of aspect 20
/// and 500 (the needle is the 7-point rule's worst case, kwavers #1916).
fn shapes() -> [[[f64; 3]; 3]; 6] {
    let h = 3f64.sqrt() / 2.0;
    [
        [[0.1, -0.2, 0.0], [1.2, 0.1, 0.1], [0.3, 0.9, -0.1]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, h, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.5, h, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.002, 0.0]],
    ]
}

/// Largest relative error of the shape moments ∫ λ_m e^{ik ŝ·y} dA of a
/// plane wave over `nodes` by `rule` at k·D = `phase`, over directions along
/// each edge, 18 in-plane directions 10° apart and two oblique ones, against
/// the degree-14 rule on 4⁴ sub-triangles.
fn plane_wave_error(nodes: [[f64; 3]; 3], phase: f64, rule: &[QuadPoint]) -> f64 {
    let diameter = triangle_characteristic_length(nodes[0], nodes[1], nodes[2]);
    let unit = |v: [f64; 3]| scale(v, 1.0 / dot(v, v).sqrt());
    let (e1, e2) = (sub(nodes[1], nodes[0]), sub(nodes[2], nodes[0]));
    let normal = unit(cross(e1, e2));
    let (u, w) = (unit(e1), cross(normal, unit(e1)));
    let mut directions = vec![
        u,
        unit(sub(nodes[2], nodes[1])),
        unit(sub(nodes[0], nodes[2])),
        unit([1.0, 1.0, 1.0]),
        unit(add(u, normal)),
    ];
    directions.extend((0..18).map(|i| {
        let angle = f64::from(i) * std::f64::consts::PI / 18.0;
        add(scale(u, angle.cos()), scale(w, angle.sin()))
    }));
    let reference_rule = Admissibility {
        ratio: 0.0,
        max_depth: 4,
        wavenumber: 1e6,
        ..Admissibility::STANDARD
    };
    let k = phase / diameter;
    directions
        .iter()
        .map(|&s| {
            let wave = |y: [f64; 3]| [Complex64::new(0.0, k * dot(s, y)).exp()];
            let [got] = integrate_shape_weighted(wave, nodes, rule);
            let [reference] = element_moments(wave, nodes, [0.0, 0.0, 10.0], reference_rule);
            let scale = reference.iter().map(|v| v.norm()).fold(0.0, f64::max);
            got.iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).norm() / scale)
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

/// Each rung meets the tolerance at the largest phase it is chosen for, on
/// every shape of [`shapes`], needles included (the 7-point rule at the
/// model's limit 1.296 erred by 1.5e-5 on the aspect-20 needle; at its
/// rung's limit 1.155 it errs by 8.5e-6, kwavers #1916). The
/// 7-point rule alone at k·D = 2.4 errs by 4.0e-4 on the skewed triangle.
#[test]
fn every_rung_meets_the_tolerance_at_its_phase_limit() {
    for nodes in shapes() {
        for &(limit, rule) in &LADDER {
            let err = plane_wave_error(nodes, limit, rule);
            assert!(
                err <= PHASE_TOLERANCE,
                "{}-point rule at k·D = {limit} on {nodes:?}: {err:.2e}",
                rule.len()
            );
        }
    }
    let fixed = plane_wave_error(shapes()[0], 2.4, LADDER[0].1);
    assert!(fixed > 1e-4, "7-point rule at k·D = 2.4: {fixed:.2e}");
}

/// Triangles beyond [`shapes`]: right-angled with legs 1 and 0.5, a tall
/// isosceles triangle on a base of 0.7, an obtuse sliver and needles with
/// a short base.
fn more_shapes() -> [[[f64; 3]; 3]; 5] {
    [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0]],
        [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [0.35, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.05, 0.0]],
        [[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.04, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.001, 1.0, 0.3]],
    ]
}

/// Each shape takes the 7-point rule up to its own limit and meets the
/// tolerance there (largest 9.0e-6 over 400 random triangles, kwavers
/// #1921). Equilateral and skewed triangles reach the model's full-tolerance
/// limit 1.296 (8.4e-6 there), which the shape-blind rung stopped at 1.155;
/// needles keep 1.155.
#[test]
fn seven_point_limit_follows_the_shape() {
    for nodes in shapes().into_iter().chain(more_shapes()) {
        let limit = seven_point_phase(nodes);
        assert!(
            (SEVEN_POINT_NEEDLE_PHASE..=SEVEN_POINT_MODEL_PHASE).contains(&limit),
            "{nodes:?}: {limit}"
        );
        let err = plane_wave_error(nodes, limit, &TRIANGLE_7PT);
        assert!(
            err <= PHASE_TOLERANCE,
            "{nodes:?} at k·D = {limit}: {err:.2e}"
        );
    }
    let [skewed, equilateral, ..] = shapes();
    assert_eq!(seven_point_phase(equilateral), SEVEN_POINT_MODEL_PHASE);
    assert_eq!(seven_point_phase(skewed), SEVEN_POINT_MODEL_PHASE);
    let needle = more_shapes()[4];
    assert!(seven_point_phase(needle) < 1.001 * SEVEN_POINT_NEEDLE_PHASE);
}

/// An element integral on an equilateral triangle at k·D = 1.25 (about five
/// elements per wavelength) takes the 7-point rule: 7 kernel evaluations,
/// where the shape-blind rung took the 12-point degree-6 rule from
/// k·D = 1.155 on (kwavers #1918 cost 1.3–1.8× assembly time in that band).
#[test]
fn well_shaped_elements_keep_the_seven_point_rule() {
    let nodes = shapes()[1];
    let k = 1.25;
    let mut calls = 0;
    let [_] = element_moments(
        |_| {
            calls += 1;
            [Complex64::new(1.0, 0.0)]
        },
        nodes,
        [0.3, 0.2, 10.0],
        Admissibility::STANDARD.at_wavenumber(k),
    );
    assert_eq!(calls, 7);
}
