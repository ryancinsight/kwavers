//! Touching pairs on graded angular boxes just below phase 12 (kwavers
//! #1921): boxes graded on the static moments alone left the oscillation
//! along a needle unchecked, and order 7 on those boxes erred by up to
//! 1.016e-5. The references are composite rules (orders 24 and 32 on 4³
//! and 6³ equal boxes per sub-map), which agree to 3e-12 on these pairs.

use super::touching_tests::{assert_composite, Case};

/// The bound asserted here, a tenth of the tolerance: on boxes graded on
/// the oscillatory moments these pairs err by at most 6.4e-8, against
/// 1.007e-5 to 1.016e-5 on boxes graded on the static moments, so a
/// partial return to static grading fails too (kwavers #1921).
const BOUND: f64 = 1e-6;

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
    for reference in [(24, 4), (32, 6)] {
        assert_composite(&[case], &BELOW_TWELVE, reference, BOUND);
    }
}

/// Needles of aspect 12 and 20 on the same short edge: static grading
/// erred by 1.007e-5 on both (kwavers #1921).
#[test]
fn needles_of_aspect_twelve_and_twenty_below_phase_twelve_meet_the_tolerance() {
    let cases = [12.0, 20.0].map(|height| needle(height, 0.492_720_091_691_247_6));
    assert_composite(&cases, &BELOW_TWELVE, (24, 4), BOUND);
}
