//! Touching pairs against high-order Sauter–Schwab references (plain tensor
//! rules on the whole cube) at the phases where the angular order is about
//! to switch, on fixtures, level-3 icosphere pairs, needles and folded
//! wedges (kwavers #1921).

use super::*;
use crate::forward::bem::burton_miller::test_mesh::{cube, icosphere};
use crate::forward::bem::geometry::FlatTriangle;
use crate::forward::bem::sauter_schwab::{
    AngularRule, PairPoint, SauterSchwab, SauterSchwabLadder, Touch, ANGULAR_LADDER,
};
use crate::forward::bem::triangle_rules::PHASE_TOLERANCE;

/// Largest relative error of S, K and K' (each against its own largest
/// reference entry).
pub(super) fn pair_error(got: &PairMoments, reference: &PairMoments) -> f64 {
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
pub(super) type Case = (&'static str, [[f64; 3]; 3], [[f64; 3]; 3], [usize; 3]);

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

/// The touch of `case`'s elements and the vertex orders of its reference
/// pair rule.
pub(super) fn touch_of(case: &Case) -> (Touch, ([usize; 3], [usize; 3])) {
    match PairRelation::of([0, 1, 2], case.3) {
        PairRelation::Coincident { x, y } => (Touch::Coincident, (x, y)),
        PairRelation::Edge { x, y } => (Touch::Edge, (x, y)),
        PairRelation::Vertex { x, y } => (Touch::Vertex, (x, y)),
        PairRelation::Disjoint => unreachable!("touching cases only"),
    }
}

/// The error of the assembly's moments of the pair at the phase
/// k·(D_x + D_y) = `phase` against those on the angular points `reference`
/// of its touch ([`touch_of`]).
pub(super) fn ladder_error(case: &Case, phase: f64, reference: &[PairPoint]) -> f64 {
    let (_, xa, ya, nodes) = *case;
    let (x, y) = (FlatTriangle::new(xa), FlatTriangle::new(ya));
    let k = phase / (x.diameter + y.diameter);
    let ladder = SauterSchwabLadder::new(phase).unwrap();
    let relation = PairRelation::of([0, 1, 2], nodes);
    let got = pair_moments(k, &x, &y, relation, ladder.for_phase(phase));
    let (touch, orders) = touch_of(case);
    let flat_self = touch == Touch::Coincident;
    let best = singular_moments(k, &x, &y, orders, reference, flat_self);
    pair_error(&got, &best)
}

/// The angular points of `order` on `boxes`³ equal boxes of every sub-map
/// of `touch`: a composite reference.
pub(super) fn composite(touch: Touch, order: usize, boxes: u32) -> Vec<PairPoint> {
    let rule = AngularRule::new(order).unwrap();
    let side = 1.0 / f64::from(boxes);
    let span = |i: u32| [f64::from(i) * side, f64::from(i + 1) * side];
    let mut points = Vec::new();
    for map in 0..touch.maps() {
        for n in 0..boxes.pow(3) {
            let (i, j, l) = (n / boxes / boxes, n / boxes % boxes, n % boxes);
            rule.for_each(touch, map, [span(i), span(j), span(l)], |p| points.push(p));
        }
    }
    points
}

/// Asserts that every pair of `cases` errs by at most `bound` at every
/// phase of `phases` against the composite reference of `order` on
/// `boxes`³ boxes.
pub(super) fn assert_composite(
    cases: &[Case],
    phases: &[f64],
    (order, boxes): (usize, u32),
    bound: f64,
) {
    for case in cases {
        let points = composite(touch_of(case).0, order, boxes);
        for &phase in phases {
            let err = ladder_error(case, phase, &points);
            assert!(
                err <= bound,
                "{} against {order},{boxes} at phase {phase}: {err:.3e}",
                case.0
            );
        }
    }
}

/// The phases just below every switch of the angular order (where each
/// order is used at its limit) up to `max`, k = 0, and the bands where the
/// former radial orders 3–5 failed just below their switches (0.05–0.73,
/// 1.2–1.99 and 3.35–3.68, up to 6.4e-4; kwavers #1921).
pub(super) fn switch_phases(max: f64) -> Vec<f64> {
    let mut phases = vec![0.0, 0.1, 0.7, 1.95, 3.6];
    phases.extend(
        ANGULAR_LADDER
            .iter()
            .map(|&(_, limit)| limit - 0.01)
            .filter(|&p| p <= max),
    );
    phases
}

pub(super) fn assert_cases(cases: &[Case], phases: &[f64], reference: &SauterSchwab) {
    for case in cases {
        for &phase in phases {
            let err = ladder_error(case, phase, reference.points(touch_of(case).0));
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
/// against order 32 at every switch up to phase 16.3, and only those whose
/// static gaps do not settle their own order (7 of 39) leave the plain
/// rule of that order: the others equal it to rounding. The former 4-D
/// rules erred by up to 2.7e-4 on such pairs (kwavers #1921).
#[test]
fn right_isosceles_cube_pairs_meet_the_tolerance_and_leave_the_ladder_only_when_flagged() {
    use crate::forward::bem::sauter_schwab::BELOW;
    use crate::forward::bem::sauter_schwab_graded::{grading, settle_statics, Grading, Settled};
    use crate::forward::bem::touching_moments::{PairFrame, Wave};
    let cases = cube_pairs();
    let reference = SauterSchwab::new(32).unwrap();
    assert_cases(&cases, &switch_phases(16.3), &reference);
    let ladder = SauterSchwabLadder::new(1.0).unwrap();
    let mut flagged = 0;
    for &(_, xa, ya, nodes) in &cases {
        let (x, y) = (FlatTriangle::new(xa), FlatTriangle::new(ya));
        let relation = PairRelation::of([0, 1, 2], nodes);
        let (touch, orders) = touch_of(&("cube", xa, ya, nodes));
        let rules = ladder.for_phase(1.0);
        let flat_self = touch == Touch::Coincident;
        let shaped = grading(&x, &y, touch, orders) == Grading::Probed { shaped: true };
        let order = rules.order(shaped);
        let plain = singular_moments(1.0, &x, &y, orders, order.points(touch), flat_self);
        let frame = PairFrame::new(&x, &y, orders, flat_self);
        let probed = matches!(grading(&x, &y, touch, orders), Grading::Probed { .. });
        let settled = settle_statics(&frame, touch, Wave::new(1.0), rules.orders_from(shaped));
        let flag = probed && !matches!(settled, Settled::Order(BELOW, _));
        let got = pair_moments(1.0, &x, &y, relation, rules);
        if flag {
            flagged += 1;
        } else {
            // The same points, summed per sub-map.
            let err = pair_error(&got, &plain);
            assert!(
                err < 1e-13,
                "{nodes:?} left the plain rule unflagged: {err:.1e}"
            );
        }
    }
    assert_eq!((flagged, cases.len()), (7, 39));
}
