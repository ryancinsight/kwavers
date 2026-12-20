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

/// An edge pair folded to a wedge of exactly 90° takes one path however
/// the pair sits in space: rounding leaves the fold's cosine at ~1e-16 of
/// either sign, which before decided between graded and checked boxes at
/// cube edges. Folds sharper than a right angle by 0.1° are still graded,
/// and flatter ones checked.
#[test]
fn right_angled_folds_take_one_path() {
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
        assert_eq!(
            fold(90.0, axis, angle),
            Grading::Checked(SPREAD_TOLERANCE),
            "rotation {i}"
        );
        assert_eq!(fold(89.9, axis, angle), Grading::Graded, "rotation {i}");
        assert_eq!(
            fold(90.1, axis, angle),
            Grading::Checked(SPREAD_TOLERANCE),
            "rotation {i}"
        );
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
/// triangles (aspect 2, from split squares) is checked or plain, never
/// graded outright: the static spread picks the few that need graded boxes
/// (`tests_touching_pairs.rs`). Before, every such pair was graded, which
/// made Galerkin assembly on a 1,728-triangle cube 13–28 % slower than
/// with the former 4-D rules.
#[test]
fn right_isosceles_cube_pairs_are_not_graded_outright() {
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
                Grading::Graded,
                "{test:?} with {t:?}"
            );
            count += 1;
        }
    }
    assert!(count > 1000, "{count} pairs");
}
