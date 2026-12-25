//! Touching pairs that an order accepted on one static gap left past the
//! tolerance (kwavers #1921): where the convergence in the angular order
//! stalls, consecutive orders agree while both err, and an order escalated
//! to its pair's own plus three was returned past phase 12 unchecked. Each
//! erred by more than 1e-5 against composite references (orders 24 and 32
//! on 4³ and 6³ boxes, which agree to 3e-12 here).

use super::touching_tests::{assert_cases, assert_composite, Case};
use crate::forward::bem::sauter_schwab::SauterSchwab;
use crate::forward::bem::triangle_rules::PHASE_TOLERANCE;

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

/// A vertex pair of disparate size sharing the test's second vertex: the
/// test element `x` and a trial element whose other corners are `far`.
fn disparate(name: &'static str, x: [[f64; 3]; 3], far: [[f64; 3]; 2]) -> Case {
    (name, x, [x[1], far[0], far[1]], [1, 6, 7])
}

/// Vertex pairs of ordinary aspects and size ratios 7.8 to 9.6, back to
/// back with normals about 8° apart: past phase 12 the static gaps
/// contract while the errors rise from one order to the next
/// (pseudo-convergence), order 15 or 18 was settled up to 1.88e-5 off in
/// the static moments, and the next order, accepted on one oscillatory
/// gap, erred by 1.53e-5 at phase 27.19 (aspects 2.99 and 1.68, ratio
/// 9.6), 1.34e-5 at 40.476 (3.10 and 1.60, ratio 9.0) and 1.94e-5 at 46.4
/// (5.57 and 1.69, ratio 7.75). On graded boxes they err by at most 6.5e-8
/// (kwavers #1921). The composite rules of orders 24 and 32 on 4³ and 6³
/// boxes and an adaptive reference agree to 1.5e-12 on them.
#[test]
fn vertex_pairs_of_disparate_size_meet_the_tolerance_at_high_phases() {
    let pairs = [
        (
            disparate(
                "vertex pair of size ratio 9.6",
                [
                    [-0.018_440_300_591_238, 0.0, 0.004_138_121_738_342_3],
                    [
                        -0.715_068_759_398_695,
                        0.305_580_261_431_828_5,
                        0.501_802_620_740_664_3,
                    ],
                    [
                        -0.767_401_883_762_760_9,
                        0.379_549_384_650_884_4,
                        0.194_069_119_581_044,
                    ],
                ],
                [
                    [
                        -0.330_745_591_800_195,
                        0.135_882_883_348_804_86,
                        7.116_829_578_628_281,
                    ],
                    [
                        -6.262_590_428_511_782,
                        4.033_111_528_668_135,
                        2.107_071_880_164_426_6,
                    ],
                ],
            ),
            27.19,
        ),
        (
            disparate(
                "vertex pair of size ratio 9.0",
                [
                    [0.0, 0.0, 0.0],
                    [
                        -0.722_732_726_049_535_1,
                        0.305_580_261_431_828_5,
                        0.501_802_620_740_664_3,
                    ],
                    [
                        -0.766_241_393_668_265_5,
                        0.379_549_384_650_884_4,
                        0.194_069_119_581_044,
                    ],
                ],
                [
                    [
                        -0.419_790_593_427_279,
                        0.128_952_799_520_368_14,
                        6.904_678_575_811_972,
                    ],
                    [
                        -6.262_590_428_511_782,
                        4.083_713_457_250_766,
                        2.416_501_988_422_386,
                    ],
                ],
            ),
            40.476,
        ),
        (
            disparate(
                "vertex pair of size ratio 7.75",
                [
                    [
                        0.070_173_274_518_992_19,
                        -0.083_145_452_350_032_83,
                        0.009_773_590_246_540_132,
                    ],
                    [
                        -0.864_514_380_529_5,
                        0.391_100_840_746_576_1,
                        0.399_043_343_110_682_7,
                    ],
                    [
                        -0.886_306_217_106_683,
                        0.401_970_234_318_287_1,
                        0.194_069_119_581_044,
                    ],
                ],
                [
                    [
                        -0.419_790_593_427_279,
                        -0.071_941_837_302_728_88,
                        6.733_244_550_205_226,
                    ],
                    [
                        -6.459_976_718_407_616,
                        4.287_462_039_715_953,
                        2.299_074_104_761_437,
                    ],
                ],
            ),
            46.4,
        ),
    ];
    for (case, phase) in pairs {
        assert_composite(&[case], &[phase], (24, 4), 0.1 * PHASE_TOLERANCE);
    }
}

/// Vertex pairs of size ratio 3.85 and 3.76 (aspects 5.22 and 1.66, and
/// 5.23 and 1.60; normals about 14° apart), below the size-ratio limit,
/// so probed: past phase 27 the error need not fall with the order, and
/// at phase 34.59 orders 12 to 17 of the first err by 9.7e-6, 1.7e-5,
/// 1.4e-5, 7.1e-6, 2.6e-6 and 6.6e-7 while their gaps run 6.5e-5, 9.4e-6,
/// 3.6e-6, 6.4e-6, 4.5e-6 and 2.1e-6. The two gaps ending at order 14
/// settled it 1.36e-5 off at 34.59 and 1.41e-5 at 36.0, and the second
/// pair 1.58e-5 at 36.666 (kwavers #1921), where the next gap grew; with
/// the next order's gap checked they reach graded boxes and err by 3e-9.
/// The composite rules of orders 24 and 32 on 4³ and 6³ boxes and an
/// adaptive reference agree to 1e-12 on them.
#[test]
fn probed_vertex_pairs_settle_no_order_whose_next_gap_grows() {
    let x = |z: f64, x1: f64| {
        [
            [0.081_651_540_213_992_35, -0.083_145_452_350_032_83, z],
            [x1, 0.391_100_840_746_576_1, 0.399_043_343_110_682_7],
            [
                -0.886_306_217_106_683,
                0.459_644_788_011_571_94,
                0.194_069_119_581_044,
            ],
        ]
    };
    let first = disparate(
        "vertex pair of size ratio 3.85",
        x(0.009_773_590_246_540_132, -0.864_514_380_529_5),
        [
            [
                -0.608_684_609_211_753,
                0.299_996_103_133_945_1,
                3.648_374_656_693_466,
            ],
            [
                -3.716_702_263_621_163_3,
                2.274_170_426_845_295,
                1.354_760_911_513_799_3,
            ],
        ],
    );
    let second = disparate(
        "vertex pair of size ratio 3.76",
        x(0.005_371_097_662_666_858, -0.863_848_752_221_004_9),
        [
            [
                -0.770_701_250_472_626_9,
                0.280_668_201_458_113_3,
                3.648_374_656_693_466,
            ],
            [
                -3.727_376_492_514_933,
                2.274_170_426_845_295,
                1.343_166_224_559_752_9,
            ],
        ],
    );
    assert_composite(&[first], &[34.59, 36.0], (24, 4), 0.1 * PHASE_TOLERANCE);
    assert_composite(&[second], &[36.666], (24, 4), 0.1 * PHASE_TOLERANCE);
}
