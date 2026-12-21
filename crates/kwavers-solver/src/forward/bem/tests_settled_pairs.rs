//! Touching pairs that an order accepted on one static gap left past the
//! tolerance (kwavers #1921): where the convergence in the angular order
//! stalls, consecutive orders agree while both err, and an order escalated
//! to its pair's own plus three was returned past phase 12 unchecked. Each
//! erred by more than 1e-5 against composite references (orders 24 and 32
//! on 4³ and 6³ boxes, which agree to 3e-12 here).

use super::touching_tests::{assert_cases, Case};
use crate::forward::bem::sauter_schwab::SauterSchwab;

/// An edge pair of a cube mesh (6 × 6 squares per face) jittered by 0.2 of
/// the side (seed 109; aspects 2.59 and 2.26): order 7 errs by 9.6e-5,
/// orders 8 and 9 both by 1.2e-5, and their static gap, 9.3e-6, accepted
/// order 9, which erred by 1.15e-5 at phase 0 and by more than 1e-5 up to
/// phase 12 (kwavers #1921).
#[test]
fn stalled_jittered_cube_edge_pair_meets_the_tolerance() {
    let case: Case = (
        "jittered cube 109, edge",
        [
            [
                -0.19368395030759608,
                0.35993697180953144,
                -0.5135695067665519,
            ],
            [-0.1979981245744241, 0.4806115724955402, -0.5202342514435265],
            [
                0.030598397735279635,
                0.5066115571281106,
                -0.47175242642087406,
            ],
        ],
        [
            [-0.1979981245744241, 0.4806115724955402, -0.5202342514435265],
            [
                0.003965086801824204,
                0.5068616944146164,
                -0.32232505719894244,
            ],
            [
                0.030598397735279635,
                0.5066115571281106,
                -0.47175242642087406,
            ],
        ],
        [1, 5, 2],
    );
    let phases = [0.0, 3.6, 6.5, 9.3, 11.99];
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
}

/// An edge pair of a split-quad cylinder (ratio 2, jittered by 0.3 of the
/// chord; aspects 3.38 and 5.14): its shaped order 8 escalated to 11, its
/// own plus three, for which no next order was at hand past phase 12;
/// order 11 erred by 1.7e-5 at phases 12.38 to 15.52 (kwavers #1921).
#[test]
fn cylinder_edge_pair_escalated_to_the_top_meets_the_tolerance() {
    let case: Case = (
        "jittered cylinder 101, edge",
        [
            [0.7122321327076147, 0.6865002075103287, 1.6270885726576318],
            [0.7850314378608473, 0.6336909272268573, 2.0482534992059795],
            [0.8641163255064104, 0.520690288709617, 2.020149031926942],
        ],
        [
            [0.8641163255064104, 0.520690288709617, 2.020149031926942],
            [0.7850314378608473, 0.6336909272268573, 2.0482534992059795],
            [0.6925227700414565, 0.7045006627364228, 2.540722477251688],
        ],
        [2, 1, 5],
    );
    let phases = [0.0, 12.38, 13.5, 15.52];
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
}

/// An edge pair folded to a wedge of 10.8° (aspects 2.30 and 2.25): its
/// shaped order 9 escalated to 12 on a gap of 8.2e-6 while orders 11 and
/// 12 erred by 2.6e-5 and 2.5e-5, and order 12 was returned unchecked at
/// phases 15.6 to 18.6, erring by 2.34e-5 (kwavers #1921).
#[test]
fn sharp_wedge_edge_pair_meets_the_tolerance() {
    let case: Case = (
        "edge pair, 10.8° wedge",
        [
            [0.0, 0.0, 0.0],
            [0.0631239268370777, 0.2814608525108901, -0.9574942080057248],
            [-0.7369533630708136, 0.6686797532790831, 0.29619820412155284],
        ],
        [
            [0.0631239268370777, 0.2814608525108901, -0.9574942080057248],
            [0.0, 0.0, 0.0],
            [-0.7651935428876656, 0.4763964693030618, 0.1990624835581658],
        ],
        [1, 0, 5],
    );
    let phases = [0.0, 15.6, 17.0, 18.6];
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
}

/// An edge pair folded to a wedge of 107° (aspects 2.36 and 4.88): its
/// shaped order 8 escalated to 11 on a gap of 9.5e-6 with a static error
/// of 1.2e-5, and order 11 was returned unchecked at phases 12.5 to 15.5,
/// erring by 1.07e-5 (kwavers #1921).
#[test]
fn obtuse_wedge_edge_pair_of_aspect_five_meets_the_tolerance() {
    let case: Case = (
        "edge pair, 107° wedge",
        [
            [0.0, 0.0, 0.0],
            [-0.8599722570031106, -0.504087935086689, 0.07964339825129199],
            [0.7785394205998426, -0.9136195810060906, 0.42563377081970044],
        ],
        [
            [0.7785394205998426, -0.9136195810060906, 0.42563377081970044],
            [-0.8599722570031106, -0.504087935086689, 0.07964339825129199],
            [
                -0.5650137368875734,
                -0.7867319959053927,
                -0.14280307458754937,
            ],
        ],
        [2, 1, 5],
    );
    let phases = [0.0, 12.5, 14.0, 15.5];
    assert_cases(&[case], &phases, &SauterSchwab::new(32).unwrap());
}
