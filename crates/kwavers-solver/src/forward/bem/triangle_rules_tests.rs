use super::*;
use crate::forward::bem::geometry::{dot, scale, sub, triangle_characteristic_length};
use crate::forward::bem::integrals::{element_moments, Admissibility};
use crate::forward::bem::quadrature::integrate_shape_weighted;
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

/// The ladder's phase limits are the error model's, and the chosen rule
/// grows with the phase.
#[test]
fn ladder_follows_the_error_model() {
    for (&degree, &(limit, _)) in DEGREES.iter().zip(&LADDER) {
        let model = max_phase(degree, PHASE_TOLERANCE);
        assert!(
            (limit - model).abs() < 1e-6 * model,
            "{degree}: {limit} vs {model}"
        );
    }
    assert_eq!(rule_for_phase(0.0).len(), 7);
    assert_eq!(rule_for_phase(2.4).len(), 16);
    assert_eq!(rule_for_phase(MAX_RULE_PHASE).len(), MAX_RULE_POINTS);
    assert_eq!(rule_for_phase(1e3).len(), MAX_RULE_POINTS);
}

/// Each rung meets the tolerance at the largest phase it is chosen for:
/// the shape moments ∫ λ_m e^{ik ŝ·y} dA of a plane wave over a triangle,
/// at k·D on the rung's limit and for directions along each edge and
/// oblique to the plane, against the degree-14 rule on 4⁴ sub-triangles.
/// The 7-point rule alone at k·D = 2.4 errs by 4.0e-4 here.
#[test]
fn every_rung_meets_the_tolerance_at_its_phase_limit() {
    let nodes = [[0.1, -0.2, 0.0], [1.2, 0.1, 0.1], [0.3, 0.9, -0.1]];
    let diameter = triangle_characteristic_length(nodes[0], nodes[1], nodes[2]);
    let unit = |v: [f64; 3]| scale(v, 1.0 / dot(v, v).sqrt());
    let directions = [
        unit(sub(nodes[1], nodes[0])),
        unit(sub(nodes[2], nodes[1])),
        unit(sub(nodes[0], nodes[2])),
        unit([1.0, 1.0, 1.0]),
    ];
    let reference_rule = Admissibility {
        ratio: 0.0,
        max_depth: 4,
        wavenumber: 1e6,
    };
    let error_at = |phase: f64, rule: &[QuadPoint]| {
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
    };
    for &(limit, rule) in &LADDER {
        let err = error_at(limit, rule);
        assert!(
            err <= PHASE_TOLERANCE,
            "{}-point rule at k·D = {limit}: {err:.2e}",
            rule.len()
        );
    }
    let fixed = error_at(2.4, LADDER[0].1);
    assert!(fixed > 1e-4, "7-point rule at k·D = 2.4: {fixed:.2e}");
}
