use super::*;
use crate::forward::bem::geometry::{triangle_area_normal, FlatTriangle};
use crate::forward::bem::singular::{duffy_moments, ApexLocation, UnitGaussLegendre};

const K: f64 = 2.0;

/// `pair_moments` of two triangles given by their corners.
fn moments(
    k: f64,
    x: [[f64; 3]; 3],
    y: [[f64; 3]; 3],
    relation: PairRelation,
    rules: &SauterSchwab,
) -> PairMoments {
    pair_moments(
        k,
        &FlatTriangle::new(x),
        &FlatTriangle::new(y),
        relation,
        rules,
    )
}

/// `admissibility` choosing rules and wavelength splits for four times the
/// phase k·D, so the reference resolves e^{ikR} well past the rule under
/// test (its model error at the true phase is below 4^{-(p+1)} of the
/// assembly's tolerance).
fn resolved(admissibility: Admissibility, k: f64) -> Admissibility {
    admissibility.at_wavenumber(4.0 * k)
}

/// `[S, K, K']` pair moments by a nested reference rule: the identical pair
/// with a 7-point rule on each of 4^depth uniform sub-triangles of the test
/// element around an inner Duffy rule about x; every other pair with the
/// outer rule subdivided towards the trial element (η = `ratio`, down to
/// `depth` levels) around the adaptive inner rule.
fn reference_moments(
    k: f64,
    x_nodes: [[f64; 3]; 3],
    y_nodes: [[f64; 3]; 3],
    same: bool,
    (ratio, depth): (f64, usize),
) -> PairMoments {
    let (_, n_x) = triangle_area_normal(x_nodes[0], x_nodes[1], x_nodes[2]);
    let (_, n_y) = triangle_area_normal(y_nodes[0], y_nodes[1], y_nodes[2]);
    let duffy = UnitGaussLegendre::new(16).unwrap();
    let outer: [[Complex64; 3]; 9] = panel_moments(
        |x| {
            let kernel = |y| layer_kernels(k, x, n_x, y, n_y);
            let inner: [[Complex64; 3]; 3] = if same {
                duffy_moments(kernel, y_nodes, ApexLocation::Interior(x), &duffy)
            } else {
                element_moments(kernel, y_nodes, x, resolved(Admissibility::STANDARD, k))
            };
            let mut flat = [Complex64::ZERO; 9];
            for (c, row) in inner.iter().enumerate() {
                flat[3 * c..3 * c + 3].copy_from_slice(row);
            }
            flat
        },
        x_nodes,
        |corners| {
            if same {
                0.0
            } else {
                separation_lower_bound(corners, y_nodes)
            }
        },
        resolved(
            Admissibility {
                ratio,
                max_depth: depth,
                ..Admissibility::STANDARD
            },
            k,
        ),
    );
    let mut out = [[[Complex64::ZERO; 3]; 3]; 3];
    for (c, block) in out.iter_mut().enumerate() {
        for (b, row) in outer[3 * c..3 * c + 3].iter().enumerate() {
            for (a, &v) in row.iter().enumerate() {
                block[a][b] = v;
            }
        }
    }
    out
}

fn max_relative(got: &PairMoments, reference: &PairMoments, kernel: usize) -> f64 {
    let scale = reference[kernel]
        .iter()
        .flatten()
        .map(|v| v.norm())
        .fold(0.0, f64::max);
    got[kernel]
        .iter()
        .flatten()
        .zip(reference[kernel].iter().flatten())
        .map(|(a, b)| (a - b).norm() / scale)
        .fold(0.0, f64::max)
}

const TRIANGLE: [[f64; 3]; 3] = [[0.1, -0.2, 0.0], [1.2, 0.1, 0.1], [0.3, 0.9, -0.1]];

#[test]
fn relations_put_shared_vertices_first() {
    assert_eq!(
        PairRelation::of([4, 7, 9], [9, 4, 7]),
        PairRelation::Coincident {
            x: [0, 1, 2],
            y: [1, 2, 0]
        }
    );
    assert_eq!(
        PairRelation::of([4, 7, 9], [7, 2, 4]),
        PairRelation::Edge {
            x: [0, 1, 2],
            y: [2, 0, 1]
        }
    );
    assert_eq!(
        PairRelation::of([4, 7, 9], [1, 2, 9]),
        PairRelation::Vertex {
            x: [2, 0, 1],
            y: [2, 0, 1]
        }
    );
    assert_eq!(
        PairRelation::of([4, 7, 9], [1, 2, 3]),
        PairRelation::Disjoint
    );
}

/// The edge- and vertex-adjacent partners of `TRIANGLE` (kinked out of its
/// plane) with the vertex indices that make them touch `[0, 1, 2]`.
fn partners() -> [([[f64; 3]; 3], [usize; 3]); 2] {
    [
        ([TRIANGLE[1], TRIANGLE[0], [0.4, -0.9, 0.5]], [1, 0, 5]),
        (
            [TRIANGLE[2], [-0.6, 1.4, 0.3], [-0.8, 0.2, -0.4]],
            [2, 6, 7],
        ),
    ]
}

/// The Sauter–Schwab pair moments converge exponentially in the cube
/// order: against order 10 the largest relative error of S, K and K' over
/// the three relations is 2.4e-5 at order 5 (the base order) and 3.9e-7 at
/// order 7.
#[test]
fn sauter_schwab_pairs_converge_exponentially() {
    let finest = SauterSchwab::new(10).unwrap();
    let mut cases = vec![(TRIANGLE, [0, 1, 2])];
    cases.extend(partners());
    for (partner, nodes) in cases {
        let relation = PairRelation::of([0, 1, 2], nodes);
        let best = moments(K, TRIANGLE, partner, relation, &finest);
        for (order, tolerance) in [(5, 3e-5), (7, 5e-7)] {
            let got = moments(
                K,
                TRIANGLE,
                partner,
                relation,
                &SauterSchwab::new(order).unwrap(),
            );
            for kernel in [SINGLE, DOUBLE, ADJOINT] {
                let err = if relation == PairRelation::of([0, 1, 2], [0, 1, 2]) && kernel != SINGLE
                {
                    0.0
                } else {
                    max_relative(&got, &best, kernel)
                };
                assert!(
                    err < tolerance,
                    "{relation:?} order {order} kernel {kernel}: {err:.2e}"
                );
            }
        }
    }
}

/// Identical panels: the Sauter–Schwab single layer matches an outer rule on
/// 4⁴ sub-triangles around an inner Duffy rule (4.4e-5, the error of the
/// outer rule: the potential has log-singular derivatives at the edges),
/// and K = K' = 0.
#[test]
fn coincident_single_layer_matches_outer_duffy_reference() {
    let rules = SauterSchwab::new(5).unwrap();
    let relation = PairRelation::of([0, 1, 2], [0, 1, 2]);
    let got = moments(K, TRIANGLE, TRIANGLE, relation, &rules);
    let reference = reference_moments(K, TRIANGLE, TRIANGLE, true, (0.5, 4));
    let err = max_relative(&got, &reference, SINGLE);
    assert!(err < 1e-4, "S error {err:.2e}");
    assert!(got[DOUBLE].iter().flatten().all(|v| *v == Complex64::ZERO));
    assert!(got[ADJOINT].iter().flatten().all(|v| *v == Complex64::ZERO));
}

/// Common edge and common vertex with a kink between the panels agree with
/// the adaptive outer/inner reference (outer rule refined towards the
/// partner, 8 levels): S and K for both, K' for the vertex pair. At the
/// common edge the outer integrand of K' is log-singular, which the
/// reference resolves too slowly (9e-4 at 8 levels); K' is checked there
/// through K' = Kᵀ instead.
#[test]
fn touching_pairs_match_adaptive_reference() {
    let rules = SauterSchwab::new(5).unwrap();
    for (partner, nodes) in partners() {
        let relation = PairRelation::of([0, 1, 2], nodes);
        let got = moments(K, TRIANGLE, partner, relation, &rules);
        let reference = reference_moments(K, TRIANGLE, partner, false, (0.5, 8));
        let kernels: &[usize] = match relation {
            PairRelation::Edge { .. } => &[SINGLE, DOUBLE],
            _ => &[SINGLE, DOUBLE, ADJOINT],
        };
        for &kernel in kernels {
            let err = max_relative(&got, &reference, kernel);
            assert!(err < 5e-5, "{relation:?} kernel {kernel}: {err:.2e}");
        }
    }
}

/// ∫∫ λ_a(x) λ_b(y) ∂G/∂n_x over (τ_x, τ_y) equals ∫∫ λ_b(x) λ_a(y) ∂G/∂n_y
/// over (τ_y, τ_x): the K' moments of a pair are the transposed K moments of
/// the swapped pair, whichever rule integrates them.
#[test]
fn adjoint_moments_are_transposed_double_layer_moments() {
    let rules = SauterSchwab::new(5).unwrap();
    for (partner, nodes) in partners() {
        let forward = moments(
            K,
            TRIANGLE,
            partner,
            PairRelation::of([0, 1, 2], nodes),
            &rules,
        );
        let swapped = moments(
            K,
            partner,
            TRIANGLE,
            PairRelation::of(nodes, [0, 1, 2]),
            &rules,
        );
        let mut transposed = swapped;
        for a in 0..3 {
            for b in 0..3 {
                transposed[DOUBLE][a][b] = swapped[DOUBLE][b][a];
            }
        }
        let err = max_relative(&[forward[ADJOINT]; 3], &[transposed[DOUBLE]; 3], SINGLE);
        assert!(err < 5e-5, "{nodes:?}: {err:.2e}");
    }
}

/// Disjoint pairs against a finer subdivision (η = 0.2, rules and
/// wavelength splits chosen for four times the phase): 1.2e-7 for a pair
/// 0.25 apart (one triangle above the other, outer rule refined; 2.3e-8
/// while the 7-point rule also took the inner half-panels at k·D = 1.22,
/// which the degree-6 rule takes since its rung was lowered to 1.15 for
/// needles, kwavers #1916: both are the near-field error of the η rule,
/// far below the 1e-5 tolerance), 1.3e-6
/// for one about its own size away (the η = ½ rule's distance error, as
/// before), and for a far pair 2.6e-6 at k·diameter = 0.6, 1.9e-8 at
/// k·diameter = 2.4 (under three elements per wavelength, degree-8 rules)
/// and 6.6e-8 at k·diameter = 4.9 (degree 10). With the 7-point rule alone
/// the pair at k·diameter = 2.4 was off by 3.3e-4 (kwavers #1911).
#[test]
fn disjoint_pairs_match_subdivided_reference() {
    let rules = SauterSchwab::new(5).unwrap();
    let shift = |d: [f64; 3]| TRIANGLE.map(|p| add(p, d));
    for (offset, k, tolerance) in [
        ([0.0, 0.0, 0.25], K, 2e-7),
        ([1.4, 0.2, 0.6], K, 2e-6),
        ([4.0, -3.0, 2.0], 0.5, 3e-6),
        ([4.0, -3.0, 2.0], K, 1e-7),
        ([4.0, -3.0, 2.0], 2.0 * K, 1e-7),
    ] {
        let partner = shift(offset);
        let got = moments(k, TRIANGLE, partner, PairRelation::Disjoint, &rules);
        let reference = reference_moments(k, TRIANGLE, partner, false, (0.2, 8));
        for kernel in [SINGLE, DOUBLE, ADJOINT] {
            let err = max_relative(&got, &reference, kernel);
            assert!(
                err < tolerance,
                "offset {offset:?} kernel {kernel}: {err:.2e}"
            );
        }
    }
}

/// Touching pairs take the Sauter–Schwab order of their phase
/// k·(D_x + D_y): against order 12 every relation stays within the phase
/// tolerance (1e-5) at k = 2, 4 and 6 (k·D up to 7.3, about 0.9 elements
/// per wavelength). At the fixed order 5 the vertex pair at k = 4 was off
/// by 2.2e-3 and at k = 6 by 3.7e-2.
#[test]
fn touching_pair_orders_follow_the_phase() {
    use crate::forward::bem::sauter_schwab::SauterSchwabLadder;
    use crate::forward::bem::triangle_rules::PHASE_TOLERANCE;
    let finest = SauterSchwab::new(12).unwrap();
    let mut cases = vec![(TRIANGLE, [0, 1, 2])];
    cases.extend(partners());
    for k in [K, 2.0 * K, 3.0 * K] {
        for &(partner, nodes) in &cases {
            let relation = PairRelation::of([0, 1, 2], nodes);
            let (x, y) = (FlatTriangle::new(TRIANGLE), FlatTriangle::new(partner));
            let phase = k * (x.diameter + y.diameter);
            let ladder = SauterSchwabLadder::new(phase).unwrap();
            let got = pair_moments(k, &x, &y, relation, ladder.for_phase(phase));
            let best = pair_moments(k, &x, &y, relation, &finest);
            for kernel in [SINGLE, DOUBLE] {
                let err = max_relative(&got, &best, kernel);
                assert!(
                    err < PHASE_TOLERANCE,
                    "k = {k} {relation:?} kernel {kernel}: {err:.2e}"
                );
            }
        }
    }
}

/// A vertex-adjacent pair of equilateral triangles of unit diameter, the
/// relation and shape on which the Sauter–Schwab order model is tightest.
fn equilateral_vertex_pair() -> (FlatTriangle, FlatTriangle, PairRelation) {
    let h = 3f64.sqrt();
    let x = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5 * h, 0.0]];
    let y = [x[2], [1.0, h, 0.0], [0.0, h, 0.05]];
    let relation = PairRelation::of([0, 1, 2], [2, 6, 7]);
    (FlatTriangle::new(x), FlatTriangle::new(y), relation)
}

/// Past the former cap of order 10 (phase 16.5) the ladder keeps raising
/// the order, so the vertex pair stays within the tolerance of order 18 up
/// to k·D = 12 (phase 24); order 10 errs by 2.1e-4 at phase 20 and 3.5e-3
/// at phase 24 (kwavers #1916). The model in k·(D_x + D_y) is not loose:
/// the order a model in k·max(D_x, D_y) would pick errs by 1.2e-3 at
/// k·D = 5.
#[test]
fn touching_pair_orders_escalate_with_the_phase() {
    use crate::forward::bem::sauter_schwab::{order_for_phase, SauterSchwabLadder};
    use crate::forward::bem::triangle_rules::PHASE_TOLERANCE;
    let (x, y, relation) = equilateral_vertex_pair();
    let finest = SauterSchwab::new(18).unwrap();
    let error = |k: f64, order: usize| {
        let rules = SauterSchwab::new(order).unwrap();
        let got = pair_moments(k, &x, &y, relation, &rules);
        let best = pair_moments(k, &x, &y, relation, &finest);
        max_relative(&got, &best, SINGLE).max(max_relative(&got, &best, DOUBLE))
    };
    for kd in [4.0, 5.0, 8.0, 10.0, 12.0] {
        let k = kd / x.diameter.max(y.diameter);
        let phase = k * (x.diameter + y.diameter);
        let ladder = SauterSchwabLadder::new(phase).unwrap();
        let order = order_for_phase(phase);
        let got = pair_moments(k, &x, &y, relation, ladder.for_phase(phase));
        let best = pair_moments(k, &x, &y, relation, &finest);
        let err = max_relative(&got, &best, SINGLE).max(max_relative(&got, &best, DOUBLE));
        assert!(
            err < PHASE_TOLERANCE,
            "k·D = {kd}, order {order}: {err:.2e}"
        );
    }
    let k = 10.0 / x.diameter;
    assert!(error(k, 10) > 1e-4, "order 10 at k·D = 10");
    let k = 5.0 / x.diameter;
    assert_eq!(order_for_phase(k * x.diameter.max(y.diameter)), 6);
    assert!(error(k, 6) > 1e-4, "order 6 at k·D = 5");
}
