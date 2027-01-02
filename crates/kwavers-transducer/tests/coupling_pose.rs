//! Synthetic contact and pose qualification for a planar therapy aperture.
//! A lost contact transmits zero amplitude, with no drive redistribution.
//! This idealized mask omits reflections, refraction and loading changes.
//! All reported ratios are pressure amplitudes at a fixed world target,
//! normalized to undisturbed full contact. They are not clinical thresholds.

use eunomia::Complex64;
use kwavers_math::geometry::delays::focus_phase_delays;
use kwavers_transducer::{
    rayleigh_pressure, PlanarAperture, PlanarApertureShape, RayleighIntegralSpec,
};
use std::f64::consts::TAU;

const FREQUENCY_HZ: f64 = 1.0e6;
const SPEED_M_S: f64 = 1480.0;
const FOCUS_M: [f64; 3] = [0.0, 0.0, 0.040];

#[derive(Debug, Clone, Copy)]
enum Contact {
    Full,
    LeftHalf,
    CentralStrip,
    None,
}

impl Contact {
    fn amplitude(self, x_m: f64) -> f64 {
        match self {
            Self::Full => 1.0,
            Self::LeftHalf if x_m < 0.0 => 1.0,
            Self::CentralStrip if x_m.abs() < 0.006 => 1.0,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Pose {
    shift_x_m: f64,
    tilt_y_rad: f64,
}

// Rotate about the aperture centre, then translate in the world frame.
// The phase law stays frozen in probe coordinates. Evaluate the planned
// target and its co-moving control with the same set of driven faces.
fn pressures(contact: Contact, pose: Pose, order: usize) -> [Complex64; 2] {
    let (sin, cos) = pose.tilt_y_rad.sin_cos();
    let transform =
        |[x, y, z]: [f64; 3]| [cos * x + sin * z + pose.shift_x_m, y, -sin * x + cos * z];
    let coordinate = |i: i32| (f64::from(i) - 11.5) * 0.001;
    let centres: Vec<_> = (0..24)
        .flat_map(|j| (0..24).map(move |i| [coordinate(i), coordinate(j), 0.0]))
        .collect();
    let phases = focus_phase_delays(&centres, FOCUS_M, FREQUENCY_HZ, SPEED_M_S).unwrap();
    let faces: Vec<_> = centres
        .iter()
        .zip(phases.iter())
        .map(|(&point, &phase)| {
            PlanarAperture::oriented(
                transform(point),
                [sin, 0.0, cos],
                [cos, 0.0, -sin],
                PlanarApertureShape::Rectangle {
                    width_m: 0.0009,
                    height_m: 0.0009,
                },
                // The Rayleigh kernel propagates with exp(+ikR).
                Complex64::from_polar(contact.amplitude(point[0]), phase),
            )
            .unwrap()
        })
        .collect();
    let spec =
        RayleighIntegralSpec::new(TAU * FREQUENCY_HZ / SPEED_M_S, 0.0, order, order).unwrap();
    let field = rayleigh_pressure(&[FOCUS_M, transform(FOCUS_M)], &faces, &spec).unwrap();
    [field[0], field[1]]
}

const ALIGNED: Pose = Pose {
    shift_x_m: 0.0,
    tilt_y_rad: 0.0,
};

#[test]
fn mirror_symmetry_halves_complex_pressure_and_lost_contact_is_silent() {
    let full = pressures(Contact::Full, ALIGNED, 3)[0];
    let half = pressures(Contact::LeftHalf, ALIGNED, 3)[0];
    assert!(full.norm() > 0.0);
    assert!((half + half - full).norm() < 1e-12 * full.norm());
    assert_eq!(pressures(Contact::None, ALIGNED, 3)[0].norm(), 0.0);
}

#[test]
fn contact_and_pose_interact_at_the_fixed_target() {
    // Independent NumPy reference, 8x8 Gauss-Legendre per face. For each
    // nominal element centre e, surface point s and world target t, sum
    // w exp(ik(|R^T(t-d)-s| - |FOCUS_M-e|)) / |R^T(t-d)-s|.
    // Columns: aligned, +1 mm x, +2 degrees y, both. A narrower aperture
    // can lose less at a misregistered target despite losing at the focus.
    let reference = [
        (Contact::Full, [1.0, 0.77319921, 0.58781007, 0.08187551]),
        (
            Contact::CentralStrip,
            [0.51137468, 0.47897200, 0.44960307, 0.34232236],
        ),
        (Contact::LeftHalf, [0.5, 0.47332088, 0.44711449, 0.34713610]),
    ];
    let tilt = 2.0_f64.to_radians();
    let poses = [
        ALIGNED,
        Pose {
            shift_x_m: 0.001,
            ..ALIGNED
        },
        Pose {
            tilt_y_rad: tilt,
            ..ALIGNED
        },
        Pose {
            shift_x_m: 0.001,
            tilt_y_rad: tilt,
        },
    ];
    for (order, tolerance) in [(2, 6e-5), (3, 2e-7), (4, 2e-8)] {
        let full = pressures(Contact::Full, ALIGNED, order)[0].norm();
        for (contact, expected) in reference {
            let baseline = pressures(contact, ALIGNED, order)[0];
            for (pose, ratio) in poses.into_iter().zip(expected) {
                let [fixed, moving] = pressures(contact, pose, order);
                assert!(
                    (moving - baseline).norm() < 1e-11 * full,
                    "{contact:?} {pose:?}"
                );
                let actual = fixed.norm() / full;
                assert!(
                    (actual - ratio).abs() < tolerance,
                    "{contact:?} {pose:?} order {order}: {actual} vs {ratio}"
                );
            }
        }
    }
}
