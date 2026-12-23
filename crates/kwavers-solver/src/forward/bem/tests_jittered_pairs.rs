//! Touching pairs of jittered cube meshes (vertices moved by 0.15 to 0.25
//! of the side) that plain order 7, and partitions stopped by the totals of
//! S, K and K', left past the tolerance (kwavers #1921). Order 32 on the
//! whole cube agrees with composite references (orders 24 and 32 on 4³ and
//! 6³ boxes) to 1e-11 on each.

use super::touching_tests::{assert_cases, ladder_error, switch_phases, touch_of, Case};
use super::PairRelation;
use crate::forward::bem::geometry::FlatTriangle;
use crate::forward::bem::sauter_schwab::{SauterSchwab, SauterSchwabLadder, Touch};
use crate::forward::bem::sauter_schwab_graded::{
    grading, settle_statics, static_gap, Grading, Settled,
};
use crate::forward::bem::touching_moments::{PairFrame, Static, Wave};
use crate::forward::bem::triangle_rules::PHASE_TOLERANCE;

/// The grading of `case`; the static gaps of its ladder's orders at the
/// phase `phase` from two below its own up, each (the gap of the orders
/// m − 1 and m, the static error of m against order 32); and what the
/// static gaps settle, as if the pair were probed.
fn statics(case: &Case, phase: f64) -> (Grading, Vec<(f64, f64)>, Settled) {
    let (_, xa, ya, nodes) = *case;
    let (x, y) = (FlatTriangle::new(xa), FlatTriangle::new(ya));
    let (touch, orders) = match PairRelation::of([0, 1, 2], nodes) {
        PairRelation::Coincident { x, y } => (Touch::Coincident, (x, y)),
        PairRelation::Edge { x, y } => (Touch::Edge, (x, y)),
        PairRelation::Vertex { x, y } => (Touch::Vertex, (x, y)),
        PairRelation::Disjoint => unreachable!("touching cases only"),
    };
    let graded = grading(&x, &y, touch, orders);
    let frame = PairFrame::new(&x, &y, orders, touch == Touch::Coincident);
    let ladder = SauterSchwabLadder::new(phase).unwrap();
    let rules = ladder
        .for_phase(phase)
        .orders_from(graded != Grading::Probed { shaped: false });
    let moments = |rule: &SauterSchwab| frame.moments(Static, rule.points(touch)).moments();
    let best = moments(&SauterSchwab::new(32).unwrap());
    let all: Vec<_> = rules.iter().map(moments).collect();
    let steps = all
        .windows(2)
        .map(|w| {
            (
                static_gap(&frame, &w[1], &w[0]),
                static_gap(&frame, &w[1], &best),
            )
        })
        .collect();
    let k = phase / (x.diameter + y.diameter);
    let settled = settle_statics(&frame, touch, Wave::new(k), rules);
    (graded, steps, settled)
}

/// The phases where these pairs erred most: the static band (0 to 9.2),
/// the top of the order-7 band and every switch up to 16.3.
fn phases() -> Vec<f64> {
    let mut phases = vec![3.4, 4.5, 6.0, 6.5, 9.2, 12.0];
    phases.extend(switch_phases(16.3));
    phases
}

/// A vertex pair of a jittered cube mesh (8 × 8 squares per face, split
/// and jittered by 0.15 of their side; aspects 2.06 and 2.66, folded by
/// about 15°) meets the tolerance at phases 3.4 to 9.2 and at every switch
/// up to 13: plain order 7 errs by up to 1.7e-5, and a partition stopped by
/// the oscillatory totals of S, K and K' alone kept 3 boxes and erred by
/// 1.21e-5 (kwavers #1921). Order 32 agrees with composite references to
/// 1e-12 here.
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

/// A vertex pair of the same jittered cube (aspects 2.18 and 1.91) stays
/// within half the tolerance: the spread of its static totals, 3.9e-6,
/// passed a former tolerance of 5e-6 while plain order 7 erred by 8.2e-6
/// (a margin of 1.2×); its static moments' gap is 5.5e-5 (kwavers #1921).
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
        let err = ladder_error(&case, phase, reference.points(touch_of(&case).0));
        assert!(err <= 0.5 * PHASE_TOLERANCE, "phase {phase}: {err:.2e}");
    }
}

/// A vertex pair of a cube mesh jittered by 0.2 of the side (seed 40;
/// aspects 3.00 and 2.04) meets the tolerance at every phase: plain order
/// 7 errs by 2.39e-5 at phase 0 (1.5e-5 up to 6.5, in K), and the partition
/// on the totals of S, K and K' stopped at the whole cube and returned it.
/// Its static gap at order 7 is 1.26e-4 (kwavers #1921).
#[test]
fn jittered_cube_vertex_pair_of_aspect_three_meets_the_tolerance() {
    let case: Case = (
        "jittered cube, aspects 3.00 and 2.04",
        [
            [
                -0.47678199641611163,
                -0.5173699245954706,
                -0.5098209063058344,
            ],
            [
                -0.3375780037304447,
                -0.3469247278656503,
                -0.4795035982176388,
            ],
            [
                -0.3535328802052954,
                -0.48323875986330445,
                -0.491997822978373,
            ],
        ],
        [
            [
                -0.3535328802052954,
                -0.48323875986330445,
                -0.491997822978373,
            ],
            [
                -0.19514987261856623,
                -0.5184874607069561,
                -0.532346730296454,
            ],
            [
                -0.1383623254085411,
                -0.48279456938833026,
                -0.3354687154829414,
            ],
        ],
        [2, 5, 6],
    );
    assert_cases(&[case], &phases(), &SauterSchwab::new(32).unwrap());
}

/// A coincident pair of a cube mesh jittered by 0.25 of the side (seed 36;
/// aspect 3.64) meets the tolerance at every phase: plain order 7 errs by
/// 2.0e-5 to 2.59e-5 at phases 0 to 13 (in S), which the partition on the
/// totals returned unsplit (kwavers #1921).
#[test]
fn jittered_cube_coincident_pair_of_aspect_three_and_a_half_meets_the_tolerance() {
    let x = [
        [
            -0.4630133466328861,
            -0.5230916138216205,
            -0.5409703218573353,
        ],
        [-0.5020555888215503, -0.296908916954278, -0.2998116065959506],
        [
            -0.46787833059438405,
            -0.35657144107184235,
            -0.4959778897181988,
        ],
    ];
    let case: Case = ("jittered cube, coincident", x, x, [0, 1, 2]);
    assert_cases(&[case], &phases(), &SauterSchwab::new(32).unwrap());
}

/// A vertex pair of a cube mesh jittered by 0.25 of the side (seed 38;
/// aspects 2.32 and 2.74) meets the tolerance: plain order 7, which the
/// partition on the totals returned, errs by 1.02e-5 at phases 0 to 0.7
/// (kwavers #1921).
#[test]
fn jittered_cube_vertex_pair_of_aspects_two_and_a_half_meets_the_tolerance() {
    let case: Case = (
        "jittered cube, aspects 2.32 and 2.74",
        [
            [0.5000916773594252, 0.3605618463735853, 0.17476514723780415],
            [0.5090948987460063, 0.4777414170875069, 0.14967371521606593],
            [0.4699825065016455, 0.5248896046816968, 0.3479444803857219],
        ],
        [
            [0.35756455882735166, 0.4980850014828747, 0.319980048859161],
            [0.47364316967312203, 0.5415691007611987, 0.5004102544568443],
            [0.4699825065016455, 0.5248896046816968, 0.3479444803857219],
        ],
        [5, 6, 2],
    );
    let mut phases = vec![0.35, 0.7];
    phases.extend(switch_phases(16.3));
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
}

/// An edge pair of a cube mesh jittered by 0.2 of the side (seed 65;
/// aspects 1.54 and 1.71, so plain on the ladder) meets the tolerance at
/// the top of every band from order 11 on, where the ladder's own order
/// errs by 1.1e-5 to 1.3e-5 from the oscillation (kwavers #1921).
#[test]
fn jittered_cube_edge_pair_meets_the_tolerance_at_the_top_of_every_band() {
    let case: Case = (
        "jittered cube, regular edge pair",
        [
            [
                -0.48223653299110614,
                -0.4783764364687035,
                -0.4993695307406077,
            ],
            [
                -0.4964563281966046,
                -0.4796999113380516,
                -0.31631094178126784,
            ],
            [
                -0.4914612364414171,
                -0.35997069559444395,
                -0.3597037462080338,
            ],
        ],
        [
            [
                -0.4964563281966046,
                -0.4796999113380516,
                -0.31631094178126784,
            ],
            [
                -0.5048029538113895,
                -0.3507347373728213,
                -0.15627093845820833,
            ],
            [
                -0.4914612364414171,
                -0.35997069559444395,
                -0.3597037462080338,
            ],
        ],
        [1, 5, 2],
    );
    let phases = [27.19, 30.89, 34.59, 38.49, 42.49, 46.39];
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
}

/// A vertex pair of a cube mesh jittered by 0.25 of the side (seed 70;
/// aspects 2.07 and 1.31) meets the tolerance at high phases: its static
/// gaps shrink slowly from order to order (2.3e-5 at order 13, 1.2e-5 at
/// 14), while the errors stall (1.0e-5 and 1.2e-5 at phase 27.2), so an
/// escalation that accepted a gap below 1.5e-5 erred by 2.0e-5 at phase
/// 34.6. The order that two consecutive gaps settle errs by less than half
/// the tolerance in its static moments, which the next order's check past
/// phase 12 does not see: a single gap within 1.5e-5 settles order 14 at
/// phase 27.2, whose static moments err by 7.1e-6 (kwavers #1921).
#[test]
fn jittered_cube_vertex_pair_with_stalling_gaps_meets_the_tolerance() {
    let case: Case = (
        "jittered cube, stalling vertex pair",
        [
            [-0.3009230655745992, 0.45878637928896643, -0.529470098408952],
            [
                -0.20176746023604908,
                0.47624967496300435,
                -0.3123968554927869,
            ],
            [
                -0.15770549536137457,
                0.5217241784616942,
                -0.4620563216862967,
            ],
        ],
        [
            [
                -0.33004805269357046,
                0.37195546965677356,
                -0.5225735854648093,
            ],
            [
                -0.15770549536137457,
                0.5217241784616942,
                -0.4620563216862967,
            ],
            [-0.1351678095911195, 0.30866289962510285, -0.534520473216768],
        ],
        [5, 2, 6],
    );
    let phases = [0.0, 3.6, 27.2, 30.9, 34.6];
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
    for phase in phases {
        let (_, steps, settled) = statics(&case, phase);
        if let Settled::Order(at, _) = settled {
            let error = steps[at - 1].1;
            assert!(
                error <= 0.5 * PHASE_TOLERANCE,
                "phase {phase}: order {at} {error:.2e}"
            );
        }
    }
}

/// A coincident pair of a cube mesh jittered by 0.25 of the side (seed 74;
/// aspect 3.92) meets the tolerance on graded boxes, where it is sent
/// outright: its static gap at order 8, 1.4e-5, passed a tolerance of
/// 1.5e-5 on its own while order 8 erred by 1.9e-5, and the gaps stagnate
/// (2.7e-5 at order 9, 8.4e-6 at 10), so below phase 12.38 no two
/// consecutive gaps settle an order up to its own plus three either (a
/// single gap below 1e-5 would take order 10), and past it they settle
/// order 11 (kwavers #1921).
#[test]
fn jittered_cube_coincident_pair_of_aspect_four_meets_the_tolerance() {
    let x = [
        [0.3014920586888593, 0.30642957424381445, 0.4867914323226452],
        [0.5273872374188108, 0.37114243940902664, 0.4838295232276677],
        [0.5374210709332302, 0.46365661345267617, 0.4677753915699594],
    ];
    let case: Case = ("jittered cube, coincident of aspect 3.92", x, x, [0, 1, 2]);
    for phase in [0.0, 12.99, 13.0] {
        let (graded, steps, settled) = statics(&case, phase);
        assert_eq!(graded, Grading::Partitioned, "phase {phase}");
        match settled {
            // Order 11, from its own order 8 past phase 12.38.
            Settled::Order(at, _) => assert!(phase > 12.38 && steps[at - 1].1 < 1e-6),
            Settled::Partition(_) => assert!(phase < 12.38, "phase {phase}: {steps:?}"),
        }
    }
    assert_cases(
        &[case],
        &[0.0, 3.6, 12.99, 13.0],
        &SauterSchwab::new(32).unwrap(),
    );
}
