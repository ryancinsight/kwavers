//! Tests for [`FlexibleTransducerArray`](super::FlexibleTransducerArray).

use super::*;
use kwavers_signal::NullSignal;

#[test]
fn position_visitor_matches_owned_positions() {
    let source =
        FlexibleTransducerArray::new(FlexibleTransducerConfig::default(), Arc::new(NullSignal))
            .expect("default flexible array builds");
    let mut visited = Vec::new();
    source.for_each_position(&mut |position| visited.push(position));
    assert_eq!(visited, source.positions());
    assert_eq!(visited.len(), 128);
}

fn rows_to_array(rows: &[[f64; 3]]) -> leto::Array2<f64> {
    let mut a = leto::Array2::zeros([rows.len(), 3]);
    for (i, r) in rows.iter().enumerate() {
        for (axis, &value) in r.iter().enumerate() {
            a[[i, axis]] = value;
        }
    }
    a
}

fn normal_row(normals: &leto::Array2<f64>, i: usize) -> [f64; 3] {
    [normals[[i, 0]], normals[[i, 1]], normals[[i, 2]]]
}

/// #1365: elements on an arc of radius 30 mm in the x–z plane, concave
/// toward +z, must get the inward surface normal `(−sin a, 0, cos a)`, which
/// lies in the bending plane and is perpendicular to the curve tangent
/// (do Carmo 1976, §1-5: the principal normal, not the binormal `t₁ × t₂`).
#[test]
fn bent_array_normals_are_the_in_plane_surface_normals() {
    let radius = 0.03;
    let angles: Vec<f64> = (0..9).map(|i| -0.4 + 0.1 * f64::from(i)).collect();
    let rows: Vec<[f64; 3]> = angles
        .iter()
        .map(|&a| [radius * a.sin(), 0.0, radius * (1.0 - a.cos())])
        .collect();
    let normals = FlexibleTransducerArray::calculate_normals(
        &rows_to_array(&rows),
        &rows_to_array(&vec![[0.0, 0.0, 1.0]; rows.len()]),
    );
    for (i, &a) in angles.iter().enumerate() {
        let n = normal_row(&normals, i);
        let expected = [-a.sin(), 0.0, a.cos()];
        let dot = n[0].mul_add(expected[0], n[1].mul_add(expected[1], n[2] * expected[2]));
        // Interior: central differences on a uniform arc give the exact
        // tangent. Ends: second-order one-sided tangent (≈ 0.014° here).
        let tolerance = if i == 0 || i == angles.len() - 1 {
            1e-6
        } else {
            1e-12
        };
        assert!(
            1.0 - dot < tolerance,
            "element {i}: normal {n:?}, expected {expected:?}"
        );
    }
}

/// #1365: a straight array tilted 30° in the x–z plane keeps normals
/// perpendicular to the array instead of falling back to (0, 0, 1).
#[test]
fn tilted_straight_array_normals_are_perpendicular_to_the_array() {
    let tilt = 30.0_f64.to_radians();
    let rows: Vec<[f64; 3]> = (0..5)
        .map(|i| {
            let s = 1e-3 * (f64::from(i) - 2.0);
            [s * tilt.cos(), 0.0, s * tilt.sin()]
        })
        .collect();
    let normals = FlexibleTransducerArray::calculate_normals(
        &rows_to_array(&rows),
        &rows_to_array(&vec![[0.0, 0.0, 1.0]; rows.len()]),
    );
    for i in 0..rows.len() {
        let n = normal_row(&normals, i);
        let expected = [-tilt.sin(), 0.0, tilt.cos()];
        for axis in 0..3 {
            assert!(
                (n[axis] - expected[axis]).abs() < 1e-12,
                "element {i}: normal {n:?}, expected {expected:?}"
            );
        }
    }
}
