//! Tests for [`FlexibleTransducerArray`](super::FlexibleTransducerArray).

use super::super::calibration::{Position, Time as Elapsed};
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
/// (do Carmo 1976, §1-5: on an arc with no inflection this is the principal
/// normal; it is not the binormal `t₁ × t₂`).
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

/// Tangent of row `i` with the same finite differences as `calculate_normals`.
fn tangent(rows: &leto::Array2<f64>, i: usize) -> [f64; 3] {
    let n = rows.shape()[0];
    let p = |r: usize| normal_row(rows, r);
    let (weights, idx): ([f64; 3], [usize; 3]) = match i {
        0 => ([-3.0, 4.0, -1.0], [0, 1, 2]),
        _ if i == n - 1 => ([3.0, -4.0, 1.0], [i, i - 1, i - 2]),
        _ => ([-1.0, 1.0, 0.0], [i - 1, i + 1, i]),
    };
    let mut t = [0.0; 3];
    for (w, r) in weights.into_iter().zip(idx) {
        for (axis, value) in t.iter_mut().enumerate() {
            *value = w.mul_add(p(r)[axis], *value);
        }
    }
    unit3(t).expect("distinct element positions")
}

/// #1365: an array tracked through `update_geometry` while it bends from flat
/// into an S, `z = A·sin(πx/X)` with inflections at x = 0 and x = ±X, keeps
/// continuous unit normals perpendicular to the tangent and in the x–z
/// bending plane. The principal normal points toward the centre of
/// curvature, so it would face +z on the concave-up lobe (x < 0) and −z on
/// the concave-down lobe (x > 0), flipping at the inflection; the surface
/// normal keeps facing +z on both lobes.
#[test]
fn s_shaped_array_normals_stay_continuous_through_update_geometry() {
    let n = 15;
    let half_span = 7e-3;
    let config = FlexibleTransducerConfig {
        num_elements: n,
        nominal_spacing: Length::from_unit::<Meter>(1e-3),
        calibration_method: CalibrationMethod::ExternalTracking {
            tracking_system: super::super::config::TrackingSystem::Optical {
                marker_positions: Vec::new(),
                camera_count: 1,
            },
            measurement_noise: TrackingLength::from_base(1e-6),
        },
        ..FlexibleTransducerConfig::default()
    };
    let mut array =
        FlexibleTransducerArray::new(config, Arc::new(NullSignal)).expect("array builds");
    let mut previous = array.geometry_state().element_normals.clone();
    for step in 1..=5 {
        let amplitude = 2e-3 * f64::from(step) / 5.0;
        let rows: Vec<[f64; 3]> = (-7..=7_i32)
            .map(|k| {
                let x = 1e-3 * f64::from(k);
                [
                    x,
                    0.0,
                    amplitude * (std::f64::consts::PI * x / half_span).sin(),
                ]
            })
            .collect();
        array
            .update_geometry(
                &rows
                    .iter()
                    .map(|row| row.map(Position::from_base))
                    .collect::<Vec<_>>(),
                Instant::new(Elapsed::from_base(0.01 * f64::from(step))).expect("finite time"),
            )
            .expect("tracking update");
        let state = array.geometry_state();
        let normals = &state.element_normals;
        for i in 0..n {
            let normal = normal_row(normals, i);
            let t = tangent(&state.element_positions, i);
            assert!(
                (dot3(normal, normal) - 1.0).abs() < 1e-12,
                "step {step}, element {i}: not unit"
            );
            assert!(
                dot3(normal, t).abs() < 1e-12,
                "step {step}, element {i}: n·t = {}",
                dot3(normal, t)
            );
            assert!(
                normal[1].abs() < 1e-12,
                "step {step}, element {i}: leaves the bending plane"
            );
            assert!(
                normal[2] > 0.0,
                "step {step}, element {i}: flipped to {normal:?}"
            );
            assert!(
                dot3(normal, normal_row(&previous, i)) > 0.9,
                "step {step}, element {i}: jumped in time"
            );
            if i + 1 < n {
                assert!(
                    dot3(normal, normal_row(normals, i + 1)) > 0.9,
                    "step {step}: normals {i} and {} are discontinuous",
                    i + 1
                );
            }
        }
        previous = normals.clone();
    }
}

#[test]
fn kalman_interval_and_geometry_use_the_same_clock() {
    let mut array =
        FlexibleTransducerArray::new(FlexibleTransducerConfig::default(), Arc::new(NullSignal))
            .expect("array");
    let frame = vec![[Position::from_base(0.0); 3]; array.config.num_elements];
    let at = |t| Instant::new(Elapsed::from_base(t)).expect("finite");
    array
        .update_geometry(&frame, at(1.0))
        .expect("at threshold");
    assert_eq!(array.geometry_state.timestamp, calibration_epoch());
    array.update_geometry(&frame, at(1.25)).expect("due");
    assert_eq!(array.geometry_state.timestamp, at(1.25));
    assert_eq!(
        array.geometry_state.position_confidence,
        array.calibration_processor.data.geometry_history[0].confidence
    );
    array
        .update_geometry(&frame, at(2.25))
        .expect("at next threshold");
    assert_eq!(array.last_update_time, at(1.25));
}
