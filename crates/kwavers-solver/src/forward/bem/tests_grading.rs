//! Which path `grading` sends touching pairs down (kwavers #1921).

use super::*;
use crate::forward::bem::burton_miller::test_mesh::cube;
use crate::forward::bem::element_pairs::PairRelation;

/// The grading of the pair of corner triples `x` and `y` (trial vertex ids
/// as in `PairRelation::of` with the test's `[0, 1, 2]`).
fn grade(x: [[f64; 3]; 3], y: [[f64; 3]; 3], ids: [usize; 3]) -> Grading {
    let (test, trial) = (FlatTriangle::new(x), FlatTriangle::new(y));
    match PairRelation::of([0, 1, 2], ids) {
        PairRelation::Coincident { x, y } => grading(&test, &trial, Touch::Coincident, (x, y)),
        PairRelation::Edge { x, y } => grading(&test, &trial, Touch::Edge, (x, y)),
        PairRelation::Vertex { x, y } => grading(&test, &trial, Touch::Vertex, (x, y)),
        PairRelation::Disjoint => unreachable!("touching pairs only"),
    }
}

/// `p` rotated about the unit axis `axis` by `angle` (Rodrigues).
fn rotate(p: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (sin, cos) = angle.sin_cos();
    let cross = [
        axis[1] * p[2] - axis[2] * p[1],
        axis[2] * p[0] - axis[0] * p[2],
        axis[0] * p[1] - axis[1] * p[0],
    ];
    let along = dot(axis, p) * (1.0 - cos);
    [0, 1, 2].map(|c| p[c] * cos + cross[c] * sin + axis[c] * along)
}

/// An edge pair of shape-regular elements is partitioned outright when
/// folded to a wedge sharper than 60°, probed up to 120°, whichever way
/// rounding leaves the cosine of a right-angled fold (~1e-16 of either
/// sign, which before decided between graded and checked boxes at cube
/// edges), and plain when flatter.
#[test]
fn folds_take_one_path_in_any_orientation() {
    let x = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.8, 0.0]];
    let fold = |degrees: f64, axis: [f64; 3], angle: f64| {
        // Exactly perpendicular before the rotation at 90°.
        let (cos, sin) = if degrees == 90.0 {
            (0.0, 1.0)
        } else {
            (degrees.to_radians().cos(), degrees.to_radians().sin())
        };
        let y = [x[1], x[0], [0.6, 0.9 * cos, -0.9 * sin]];
        let turn = |p: [f64; 3]| rotate(p, axis, angle);
        grade(x.map(turn), y.map(turn), [1, 0, 5])
    };
    let probed = Grading::Probed { shaped: false };
    let mut signs = [0usize; 2];
    for i in 0..200 {
        let t = f64::from(i);
        let (theta, phi) = (0.37 * t, 0.71 * t + 0.2);
        let axis = [
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        ];
        let angle = 0.113 * t;
        for degrees in [30.0, 59.9] {
            assert_eq!(
                fold(degrees, axis, angle),
                Grading::Partitioned,
                "{degrees}° rotation {i}"
            );
        }
        for degrees in [60.1, 89.9, 90.0, 90.1, 119.9] {
            assert_eq!(
                fold(degrees, axis, angle),
                probed,
                "{degrees}° rotation {i}"
            );
        }
        assert_eq!(fold(120.1, axis, angle), Grading::Plain, "rotation {i}");
        // The rounded cosine of the right angle takes both signs.
        let turn = |p: [f64; 3]| rotate(p, axis, angle);
        let (a, b) = (turn(x[0]), turn(x[1]));
        let (p, q) = (turn(x[2]), turn([0.6, 0.0, -0.9]));
        let edge = sub(b, a);
        let normal = |v: [f64; 3]| {
            let v = sub(v, a);
            sub(v, scale(edge, dot(v, edge) / norm_sq(edge)))
        };
        signs[usize::from(dot(normal(p), normal(q)) > 0.0)] += 1;
    }
    assert!(signs.iter().all(|&n| n > 0), "cosine signs {signs:?}");
}

/// Every touching pair on a cube's surface mesh of right-angled isosceles
/// triangles (aspect 2, from split squares) is probed or plain, never
/// partitioned outright: the gaps pick the few that need more than
/// the ladder's order (`tests_touching_pairs.rs`).
#[test]
fn right_isosceles_cube_pairs_are_not_partitioned_outright() {
    let (v, f) = cube(3);
    let corners = |t: [usize; 3]| t.map(|i| v[i]);
    let mut count = 0;
    for test in &f {
        for t in &f {
            let mut extra = 5..;
            let ids = t.map(|g| {
                test.iter()
                    .position(|&a| a == g)
                    .unwrap_or_else(|| extra.next().unwrap_or(5))
            });
            if ids.iter().all(|&i| i >= 5) {
                continue;
            }
            assert_ne!(
                grade(corners(*test), corners(*t), ids),
                Grading::Partitioned,
                "{test:?} with {t:?}"
            );
            count += 1;
        }
    }
    assert!(count > 1000, "{count} pairs");
}

/// Two consecutive gaps settle an order only when the first meets
/// the tolerance and the second contracts to at most half of it. The gaps
/// of an edge pair folded to 65° (aspects 2.66 and 4.52) grow from 8.9e-6
/// to 9.4e-6 at orders 15 and 16, where the orders err by 1.7e-5 and
/// 7.3e-6; the coincident pair of aspect 3.92 of `tests_jittered_pairs.rs`
/// has a first gap of 1.4e-5 at order 8 (erring by 1.9e-5) before a second
/// of 2.7e-5; one gap alone never settles an order; and gaps at rounding
/// settle whatever their ratio (kwavers #1921).
#[test]
fn consecutive_gaps_settle_an_order_only_when_they_contract() {
    assert!(settles(8.9e-6, 4.4e-6));
    assert!(!settles(8.86e-6, 9.43e-6));
    assert!(!settles(8.9e-6, 4.5e-6));
    assert!(!settles(1.37e-5, 2.7e-6));
    assert!(!settles(f64::INFINITY, 1e-9));
    assert!(settles(3e-13, 5e-13));
}

/// A vertex pair of shape-regular elements is probed up to a size ratio of
/// [`VERTEX_RATIO`] and partitioned outright past it, whichever element is
/// the larger (kwavers #1921).
#[test]
fn vertex_pairs_of_disparate_size_are_partitioned_outright() {
    let h = 3f64.sqrt();
    let x = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5 * h, 0.0]];
    // A second equilateral element on x's first vertex, scaled by `s` and
    // tilted out of plane.
    let trial = |s: f64| [x[0], [-s, 0.0, 0.1 * s], [-0.5 * s, -0.5 * h * s, 0.0]];
    for s in [1.0, 0.98 * VERTEX_RATIO, 1.0 / (0.98 * VERTEX_RATIO)] {
        assert!(matches!(
            grade(x, trial(s), [0, 6, 7]),
            Grading::Probed { .. }
        ));
    }
    for s in [1.02 * VERTEX_RATIO, 1.0 / (1.02 * VERTEX_RATIO), 100.0] {
        assert_eq!(grade(x, trial(s), [0, 6, 7]), Grading::Partitioned, "{s}");
    }
}
