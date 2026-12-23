//! Touching pairs on graded angular boxes just below phase 12 (kwavers
//! #1921): boxes graded on the static moments alone left the oscillation
//! along a needle unchecked, and order 7 on those boxes erred by up to
//! 1.016e-5. The references are composite rules (orders 24 and 32 on 4³
//! and 6³ equal boxes per sub-map), which agree to 3e-12 on these pairs.

use super::touching_tests::Case;
use super::*;
use crate::forward::bem::geometry::FlatTriangle;
use crate::forward::bem::sauter_schwab::{AngularRule, PairPoint, SauterSchwabLadder, Touch};
use crate::forward::bem::triangle_rules::PHASE_TOLERANCE;

/// The angular points of `order` on `boxes`³ equal boxes of every sub-map.
fn composite(touch: Touch, order: usize, boxes: u32) -> Vec<PairPoint> {
    let Ok(rule) = AngularRule::new(order) else {
        unreachable!("order {order} is tabulated")
    };
    let side = 1.0 / f64::from(boxes);
    let span = |i: u32| [f64::from(i) * side, f64::from(i + 1) * side];
    let mut points = Vec::new();
    for map in 0..touch.maps() {
        for (i, j, l) in
            (0..boxes.pow(3)).map(|n| (n / boxes / boxes, n / boxes % boxes, n % boxes))
        {
            rule.for_each(touch, map, [span(i), span(j), span(l)], |p| points.push(p));
        }
    }
    points
}

/// The assembly's error on the pair at each of `phases` against the
/// composite rule of `order` on `boxes`³ boxes.
fn composite_errors(case: &Case, phases: &[f64], order: usize, boxes: u32) -> Vec<f64> {
    let (_, xa, ya, nodes) = *case;
    let (x, y) = (FlatTriangle::new(xa), FlatTriangle::new(ya));
    let relation = PairRelation::of([0, 1, 2], nodes);
    let (touch, orders) = match relation {
        PairRelation::Coincident { x, y } => (Touch::Coincident, (x, y)),
        PairRelation::Edge { x, y } => (Touch::Edge, (x, y)),
        PairRelation::Vertex { x, y } => (Touch::Vertex, (x, y)),
        PairRelation::Disjoint => unreachable!("touching cases only"),
    };
    let points = composite(touch, order, boxes);
    phases
        .iter()
        .map(|&phase| {
            let k = phase / (x.diameter + y.diameter);
            let Ok(ladder) = SauterSchwabLadder::new(phase) else {
                unreachable!("phase {phase} is within the ladder")
            };
            let got = pair_moments(k, &x, &y, relation, ladder.for_phase(phase));
            let flat_self = touch == Touch::Coincident;
            let best = singular_moments(k, &x, &y, orders, &points, flat_self);
            super::touching_tests::pair_error(&got, &best)
        })
        .collect()
}

/// The phases just below 12, where boxes were graded on static moments.
const BELOW_TWELVE: [f64; 2] = [11.99, 12.0 - 1e-9];

/// A needle with its apex at height `height` over a unit short edge, which
/// it shares with a near-equilateral triangle folded 0.7° from flat.
fn needle(height: f64, apex: f64) -> Case {
    (
        "needle on its short edge",
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [apex, height, 0.0]],
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [
                0.500_310_770_879_825,
                -0.878_233_947_726_762_3,
                0.011_086_151_261_496_348,
            ],
        ],
        [1, 0, 5],
    )
}

/// The flat needle edge pair (aspects 15.14 and 1.16) that boxes graded on
/// the static moments left 1.007e-5 off at phase 11.99 and 1.016e-5 at
/// 12 − 1e-9, against 6.4e-8 when graded on the oscillatory moments
/// (kwavers #1921).
#[test]
fn needle_edge_pair_below_phase_twelve_meets_the_tolerance() {
    let case = needle(15.119_238_601_916_94, 0.492_720_091_691_247_6);
    for (order, boxes) in [(24, 4), (32, 6)] {
        for (err, phase) in composite_errors(&case, &BELOW_TWELVE, order, boxes)
            .into_iter()
            .zip(BELOW_TWELVE)
        {
            assert!(
                err <= PHASE_TOLERANCE,
                "{order},{boxes} at {phase}: {err:.3e}"
            );
        }
    }
}

/// Needles of aspect 12 and 20 on the same short edge: static grading
/// erred by 1.007e-5 on both (kwavers #1921).
#[test]
fn needles_of_aspect_twelve_and_twenty_below_phase_twelve_meet_the_tolerance() {
    for height in [12.0, 20.0] {
        let case = needle(height, 0.492_720_091_691_247_6);
        for (err, phase) in composite_errors(&case, &BELOW_TWELVE, 24, 4)
            .into_iter()
            .zip(BELOW_TWELVE)
        {
            assert!(
                err <= PHASE_TOLERANCE,
                "aspect {height} at {phase}: {err:.3e}"
            );
        }
    }
}
