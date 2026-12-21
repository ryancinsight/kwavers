//! Touching pairs against high-order Sauter–Schwab references (plain tensor
//! rules on the whole cube) at the phases where the angular order is about
//! to switch, on fixtures, level-3 icosphere pairs, needles and folded
//! wedges (kwavers #1921).

use super::*;
use crate::forward::bem::burton_miller::test_mesh::{cube, icosphere};
use crate::forward::bem::geometry::FlatTriangle;
use crate::forward::bem::sauter_schwab::{SauterSchwab, SauterSchwabLadder, Touch, ANGULAR_LADDER};
use crate::forward::bem::triangle_rules::PHASE_TOLERANCE;

/// Largest relative error of S, K and K' (each against its own largest
/// reference entry).
fn pair_error(got: &PairMoments, reference: &PairMoments) -> f64 {
    let mut worst = 0.0f64;
    for (block, best) in got.iter().zip(reference) {
        let scale = best.iter().flatten().map(|v| v.norm()).fold(0.0, f64::max);
        if scale > 0.0 {
            for (a, b) in block.iter().flatten().zip(best.iter().flatten()) {
                worst = worst.max((a - b).norm() / scale);
            }
        }
    }
    worst
}

/// A pair `(name, test, trial, trial vertex ids)`; the test element has ids
/// `[0, 1, 2]`.
type Case = (&'static str, [[f64; 3]; 3], [[f64; 3]; 3], [usize; 3]);

/// Shape-regular touching pairs: a skewed triangle with a kinked edge and
/// vertex partner, and equilateral triangles (flat and kinked edge pairs).
fn regular_pairs() -> [Case; 7] {
    let t = [[0.1, -0.2, 0.0], [1.2, 0.1, 0.1], [0.3, 0.9, -0.1]];
    let h = 3f64.sqrt();
    let e = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5 * h, 0.0]];
    [
        ("skewed, same", t, t, [0, 1, 2]),
        ("skewed, edge", t, [t[1], t[0], [0.4, -0.9, 0.5]], [1, 0, 5]),
        (
            "skewed, vertex",
            t,
            [t[2], [-0.6, 1.4, 0.3], [-0.8, 0.2, -0.4]],
            [2, 6, 7],
        ),
        ("equilateral, same", e, e, [0, 1, 2]),
        (
            "equilateral, flat edge",
            e,
            [e[1], e[0], [0.5, -0.5 * h, 0.0]],
            [1, 0, 5],
        ),
        (
            "equilateral, kinked edge",
            e,
            [e[1], e[0], [0.5, -0.4 * h, 0.3]],
            [1, 0, 5],
        ),
        (
            "equilateral, vertex",
            e,
            [e[2], [1.0, h, 0.0], [0.0, h, 0.05]],
            [2, 6, 7],
        ),
    ]
}

/// Every touching pair of the level-3 icosphere face at one of the
/// icosahedron's valence-5 vertices: the face itself, its 3 edge and 9
/// vertex neighbours, with the trial vertex ids in the test's local space.
fn icosphere_pairs() -> Vec<Case> {
    let (v, f) = icosphere(3);
    let Some(&test) = f.iter().find(|t| t.contains(&0)) else {
        unreachable!("vertex 0 is on the mesh")
    };
    let corners = |t: [usize; 3]| t.map(|i| v[i]);
    f.iter()
        .filter(|t| t.iter().any(|i| test.contains(i)))
        .map(|&t| {
            let mut extra = 5..;
            let ids = t.map(|g| {
                test.iter()
                    .position(|&a| a == g)
                    .unwrap_or_else(|| extra.next().unwrap_or(5))
            });
            ("icosphere", corners(test), corners(t), ids)
        })
        .collect()
}

/// The assembly's moments of the pair at the phase k·(D_x + D_y) =
/// `phase` against the plain (ungraded) tensor rule `reference` on the whole
/// cube.
fn ladder_error(case: &Case, phase: f64, reference: &SauterSchwab) -> f64 {
    let (_, xa, ya, nodes) = *case;
    let (x, y) = (FlatTriangle::new(xa), FlatTriangle::new(ya));
    let relation = PairRelation::of([0, 1, 2], nodes);
    let k = phase / (x.diameter + y.diameter);
    let ladder = SauterSchwabLadder::new(phase).unwrap();
    let got = pair_moments(k, &x, &y, relation, ladder.for_phase(phase));
    let (touch, orders) = match relation {
        PairRelation::Coincident { x, y } => (Touch::Coincident, (x, y)),
        PairRelation::Edge { x, y } => (Touch::Edge, (x, y)),
        PairRelation::Vertex { x, y } => (Touch::Vertex, (x, y)),
        PairRelation::Disjoint => unreachable!("touching cases only"),
    };
    let flat_self = touch == Touch::Coincident;
    let best = singular_moments(k, &x, &y, orders, reference.points(touch), flat_self).0;
    pair_error(&got, &best)
}

/// The phases just below every switch of the angular order (where each
/// order is used at its limit) up to `max`, k = 0, and the bands where the
/// former radial orders 3–5 failed just below their switches (0.05–0.73,
/// 1.2–1.99 and 3.35–3.68, up to 6.4e-4; kwavers #1921).
fn switch_phases(max: f64) -> Vec<f64> {
    let mut phases = vec![0.0, 0.1, 0.7, 1.95, 3.6];
    phases.extend(
        ANGULAR_LADDER
            .iter()
            .map(|&(_, limit)| limit - 0.01)
            .filter(|&p| p <= max),
    );
    phases
}

fn assert_cases(cases: &[Case], phases: &[f64], reference: &SauterSchwab) {
    for case in cases {
        for &phase in phases {
            let err = ladder_error(case, phase, reference);
            assert!(
                err <= PHASE_TOLERANCE,
                "{} {:?} at phase {phase}: {err:.2e}",
                case.0,
                case.3
            );
        }
    }
}

/// Shape-regular fixtures meet the tolerance against order 24 (converged to
/// 1e-13 here) at every switch of the angular order. Before, the radial
/// orders 3–5 just below their switches erred by up to 6.4e-4 on the
/// equilateral vertex pair at phase 0.7 and the fixed order 5 by 1.9e-5 on
/// the skewed edge pair at k = 0.
#[test]
fn regular_pairs_meet_the_tolerance_below_every_switch() {
    let reference = SauterSchwab::new(24).unwrap();
    assert_cases(&regular_pairs(), &switch_phases(f64::INFINITY), &reference);
}

/// The 13 touching pairs of a level-3 icosphere face at a valence-5 vertex
/// meet the tolerance at every switch: the former radial orders erred by
/// 5.0e-4 on such vertex pairs at phase 0.7 (k ≈ 2.2) and 3.9e-5 at 1.95.
#[test]
fn icosphere_pairs_meet_the_tolerance_below_every_switch() {
    let reference = SauterSchwab::new(24).unwrap();
    assert_cases(
        &icosphere_pairs(),
        &switch_phases(f64::INFINITY),
        &reference,
    );
}

/// Right-angled needles of aspect 12.5 (legs 1 and 0.08) touching a second
/// needle at every kind of shared entity; one long-edge partner is kinked
/// out of the plane.
fn needle_pairs() -> [Case; 6] {
    let s = 0.08;
    let n = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, s, 0.0]];
    [
        ("needle, same", n, n, [0, 1, 2]),
        (
            "needle, long edge",
            n,
            [n[1], n[0], [0.0, -s, 0.0]],
            [1, 0, 5],
        ),
        (
            "needle, kinked long edge",
            n,
            [n[1], n[0], [0.0, -0.6 * s, 0.6 * s]],
            [1, 0, 5],
        ),
        (
            "needle, short edge",
            n,
            [n[2], n[0], [-1.0, 0.0, 0.0]],
            [2, 0, 5],
        ),
        (
            "needle, apex",
            n,
            [n[1], [2.0, 0.0, 0.0], [2.0, s, 0.02]],
            [1, 6, 7],
        ),
        (
            "needle, right angle",
            n,
            [n[0], [-1.0, 0.0, 0.0], [0.0, -s, 0.02]],
            [0, 6, 7],
        ),
    ]
}

/// Needle pairs on graded angular boxes meet the tolerance against order 36
/// on the whole cube (order 30 agrees with it to 4e-12) at every switch up
/// to phase 24. The plain rules erred by up to 3.6e-2 at order 6 and 6.5e-5
/// at order 14 (kinked long edge, kwavers #1921).
#[test]
fn needle_pairs_meet_the_tolerance_below_every_switch() {
    let reference = SauterSchwab::new(36).unwrap();
    assert_cases(&needle_pairs(), &switch_phases(24.0), &reference);
}

/// Equilateral edge pairs folded to wedges of 45° and 70° between the two
/// panels meet the tolerance on graded boxes at every switch up to phase 24.
/// The plain rules erred by 5.4e-5 and 1.6e-5 there (2.4e-6 at a right
/// angle, kwavers #1921).
#[test]
fn folded_edge_pairs_meet_the_tolerance_below_every_switch() {
    let reference = SauterSchwab::new(28).unwrap();
    let h = 0.5 * 3f64.sqrt();
    let e = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, h, 0.0]];
    let cases = [45.0f64, 70.0].map(|degrees| {
        let (cos, sin) = (degrees.to_radians().cos(), degrees.to_radians().sin());
        let case: Case = (
            "folded",
            e,
            [e[1], e[0], [0.6, h * cos, -h * sin]],
            [1, 0, 5],
        );
        case
    });
    assert_cases(&cases, &switch_phases(24.0), &reference);
}

/// Vertex pairs of shape-regular elements (aspects 1.35 to 1.63) whose
/// partner folds back over the test element, from the random pairs of the
/// spread calibration (`sauter_schwab_graded.rs`).
fn folded_vertex_pairs() -> [Case; 3] {
    [
        (
            "folded vertex, 1",
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.629, 0.742, 0.0]],
            [
                [1.0, 0.0, 0.0],
                [2.16, 0.723, 0.579],
                [1.046, 1.238, -0.452],
            ],
            [1, 6, 7],
        ),
        (
            "folded vertex, 2",
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.314, 0.695, 0.0]],
            [
                [0.314, 0.695, 0.0],
                [-0.662, 1.093, 0.078],
                [-0.74, 0.095, -0.09],
            ],
            [2, 6, 7],
        ),
        (
            "folded vertex, 3",
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.311, 0.663, 0.0]],
            [
                [0.311, 0.663, 0.0],
                [-0.781, 1.065, -0.081],
                [-0.899, 0.202, 0.361],
            ],
            [2, 6, 7],
        ),
    ]
}

/// The folded vertex pairs meet the tolerance against order 32 at every
/// switch up to phase 24: their static spread sends them to graded boxes.
/// On the whole cube order 7 erred by 5.6e-5, 3.3e-5 and 1.6e-5.
#[test]
fn folded_vertex_pairs_meet_the_tolerance_below_every_switch() {
    let reference = SauterSchwab::new(32).unwrap();
    assert_cases(&folded_vertex_pairs(), &switch_phases(24.0), &reference);
}

/// A vertex pair of a jittered cube mesh (8 × 8 squares per face, split
/// and jittered by 0.15 of their side; aspects 2.06 and 2.66, folded by
/// about 15°) meets the tolerance on graded boxes at phases 3.4 to 9.2 and
/// at every switch up to 13. Its static spread at order 7 is 1.66e-5; the
/// oscillatory indicator alone stopped the partition at 3 boxes there
/// (4 at phase 0), leaving errors of 1.0e-5 to 1.21e-5, about those of
/// plain order 7 (kwavers #1921). Order 32 agrees with composite references
/// to 1e-12 here.
#[test]
fn jittered_cube_vertex_pair_meets_the_tolerance() {
    let case: Case = (
        "jittered cube, vertex",
        [
            [
                -0.3212523381708884,
                0.47856471278734614,
                -0.5212450482606894,
            ],
            [
                -0.17126763851599852,
                0.5103849205248931,
                -0.32354007384137495,
            ],
            [
                -0.15831328823713123,
                0.48865015719396176,
                -0.5073962648721384,
            ],
        ],
        [
            [
                -0.31543583226146693,
                0.5110189260193974,
                -0.34440608198088307,
            ],
            [
                -0.15014987722372317,
                0.48940560325982113,
                -0.17295119962592556,
            ],
            [
                -0.17126763851599852,
                0.5103849205248931,
                -0.32354007384137495,
            ],
        ],
        [5, 6, 1],
    );
    let mut phases = vec![3.4, 4.5, 6.0, 9.2];
    phases.extend(switch_phases(13.0));
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
}

/// A checked vertex pair of the same jittered cube (aspects 2.18 and 1.91)
/// stays within half the tolerance: its static spread, 3.9e-6, passed the
/// former moderate tolerance of 5e-6 while plain order 7 erred by 8.2e-6
/// (a margin of 1.2×); at 3.5e-6 it is flagged and graded (kwavers #1921).
#[test]
fn checked_jittered_cube_vertex_pair_keeps_a_margin() {
    let case: Case = (
        "jittered cube, checked vertex",
        [
            [0.3297050035222522, 0.30868507491575986, 0.475557065858432],
            [0.4963297234882004, 0.32659017746458935, 0.5125671388284717],
            [0.49567946201201585, 0.4868681694348318, 0.49928555860824125],
        ],
        [
            [0.4769489139326136, 0.18498061810762845, 0.35229888803244863],
            [0.48421356700907453, 0.31495143893678446, 0.3293625922261288],
            [0.4963297234882004, 0.32659017746458935, 0.5125671388284717],
        ],
        [5, 6, 1],
    );
    let reference = SauterSchwab::new(32).unwrap();
    for phase in [0.0, 0.7, 4.5, 12.99] {
        let err = ladder_error(&case, phase, &reference);
        assert!(err <= 0.5 * PHASE_TOLERANCE, "phase {phase}: {err:.2e}");
    }
}

/// Every touching pair of the triangles at a corner, on an edge and in the
/// middle of a face of a cube's surface mesh of right-angled isosceles
/// triangles (aspect 2, from split squares).
fn cube_pairs() -> Vec<Case> {
    let (v, f) = cube(3);
    let corners = |t: [usize; 3]| t.map(|i| v[i]);
    // A corner triangle, one along a cube edge (not at a corner) and one
    // in the middle of a face: 9 × 2 triangles per face, face 0 first.
    [0, 2, 8]
        .into_iter()
        .flat_map(|e| {
            let test = f[e];
            f.iter()
                .filter(move |t| t.iter().any(|i| test.contains(i)))
                .map(move |&t| {
                    let mut extra = 5..;
                    let ids = t.map(|g| {
                        test.iter()
                            .position(|&a| a == g)
                            .unwrap_or_else(|| extra.next().unwrap_or(5))
                    });
                    ("cube", corners(test), corners(t), ids)
                })
        })
        .collect()
}

/// The touching pairs of a right-isosceles cube mesh meet the tolerance
/// against order 32 at every switch up to phase 16.3, and only those that
/// the static spread flags (1 of these 39) leave the plain
/// rule of their order: the others equal it exactly. The former 4-D rules
/// erred by up to 2.7e-4 on such pairs; plain order 7 errs by up to 1.5e-5
/// on the flagged ones (kwavers #1921).
#[test]
fn right_isosceles_cube_pairs_meet_the_tolerance_and_grade_only_when_flagged() {
    use crate::forward::bem::sauter_schwab_graded::{spread_exceeds, MODERATE_SPREAD_TOLERANCE};
    let cases = cube_pairs();
    let reference = SauterSchwab::new(32).unwrap();
    assert_cases(&cases, &switch_phases(16.3), &reference);
    let ladder = SauterSchwabLadder::new(1.0).unwrap();
    let mut flagged = 0;
    for &(_, xa, ya, nodes) in &cases {
        let (x, y) = (FlatTriangle::new(xa), FlatTriangle::new(ya));
        let relation = PairRelation::of([0, 1, 2], nodes);
        let (touch, orders) = match relation {
            PairRelation::Coincident { x, y } => (Touch::Coincident, (x, y)),
            PairRelation::Edge { x, y } => (Touch::Edge, (x, y)),
            PairRelation::Vertex { x, y } => (Touch::Vertex, (x, y)),
            PairRelation::Disjoint => unreachable!("touching cases only"),
        };
        let rules = ladder.base();
        let flat_self = touch == Touch::Coincident;
        let (plain, statics) =
            singular_moments(1.0, &x, &y, orders, rules.order.points(touch), flat_self);
        let frame =
            crate::forward::bem::touching_moments::PairFrame::new(&x, &y, orders, flat_self);
        let chord = |a, b| frame.chord(a, b);
        let flag = !flat_self
            && spread_exceeds(
                touch,
                rules.grading,
                &chord,
                [x.normal, y.normal],
                statics,
                MODERATE_SPREAD_TOLERANCE,
            );
        let got = pair_moments(1.0, &x, &y, relation, rules);
        if flag {
            flagged += 1;
        } else {
            assert_eq!(got, plain, "{nodes:?} left the plain rule unflagged");
        }
    }
    assert_eq!((flagged, cases.len()), (1, 39));
}
