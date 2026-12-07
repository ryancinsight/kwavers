//! Independent circle, normal, delay and raster contract checks for #1609.

use aequitas::systems::si::quantities::{Angle, Frequency, Length, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond, One, Radian, Second};
use kwavers_grid::Grid;
use kwavers_signal::SineWave;
use kwavers_source::Source;
use kwavers_transducer::array_2d::{ArrayCurvature, TransducerArray2D, TransducerArray2DConfig};
use std::f64::consts::TAU;
use std::sync::Arc;

fn array(
    n: usize,
    center: [f64; 3],
    pitch: f64,
    width: f64,
    length: f64,
    radius: Option<f64>,
) -> TransducerArray2D {
    let m = Length::from_unit::<Meter>;
    let mut a = TransducerArray2D::new(
        TransducerArray2DConfig {
            number_elements: n,
            element_width: m(width),
            element_length: m(length),
            element_spacing: m(pitch),
            curvature: radius.map_or(ArrayCurvature::Flat, |r| ArrayCurvature::Cylindrical {
                radius: m(r),
            }),
            center_position: center.map(m),
        },
        Velocity::from_unit::<MeterPerSecond>(1500.0),
        Frequency::from_unit::<Hertz>(1e6),
    )
    .unwrap();
    a.set_signal(Arc::new(SineWave::new(1e6, 1.0, 0.0)));
    a
}

#[test]
fn independent_circle_and_signed_focusing() {
    let center = [0.017, 0.003, 0.004];
    let radius = 0.025;
    let mut a = array(25, center, 1e-3, 0.8e-3, 2e-3, Some(radius));
    for (i, e) in a.elements().iter().enumerate() {
        let theta = (i as f64 - 12.0) * 1e-3 / radius;
        let (s, c) = theta.sin_cos();
        let expected = [
            center[0] + radius * s,
            center[1] + radius * (1.0 - c),
            center[2],
        ];
        let p = e.position.map(|q| q.in_unit::<Meter>());
        let n = e.normal().map(|q| q.in_unit::<One>());
        for j in 0..3 {
            assert!((p[j] - expected[j]).abs() < 1e-14);
            assert!((n[j] - [-s, c, 0.0][j]).abs() < 1e-14);
        }
        assert!((n[0].hypot(n[1]) - 1.0).abs() < 1e-14);
        assert!((p[0] + radius * n[0] - center[0]).abs() < 1e-14);
        assert!((p[1] + radius * n[1] - center[1] - radius).abs() < 1e-14);
    }
    for heading in [-0.3_f64, 0.0, 0.3] {
        a.set_steering_angle(Angle::from_unit::<Radian>(heading))
            .unwrap();
        a.clear_focus_distance();
        let (s, c) = heading.sin_cos();
        for e in a.elements() {
            let [x, y, _] = e.position.map(|q| q.in_unit::<Meter>());
            let expected = ((x - center[0]) * s + (y - center[1]) * c) / 1500.0;
            assert!((e.time_delay.in_unit::<Second>() - expected).abs() < 1e-15);
        }
        a.set_focus_distance(Length::from_unit::<Meter>(0.07))
            .unwrap();
        let target = [center[0] + 0.07 * s, center[1] + 0.07 * c, center[2]];
        let arrivals: Vec<_> = a
            .elements()
            .iter()
            .map(|e| {
                let [x, y, z] = e.position.map(|q| q.in_unit::<Meter>());
                (x - target[0]).hypot(y - target[1]).hypot(z - target[2]) / 1500.0
                    + e.time_delay.in_unit::<Second>()
            })
            .collect();
        assert!(arrivals.iter().all(|t| (t - arrivals[0]).abs() < 1e-15));
    }
}

#[test]
fn legacy_flat_aperture_and_grid_samples_are_exact() {
    let d = 2.0_f64.powi(-10);
    let grid = Grid::new(16, 16, 16, d, d, d).unwrap();
    let a = array(1, [6.0 * d; 3], 2.0 * d, 2.0 * d, 6.0 * d, None);
    let mask = a.create_mask(&grid);
    assert_eq!(mask.iter().filter(|&&v| v != 0.0).count(), 21);
    for i in 0..16 {
        for j in 0..16 {
            for k in 0..16 {
                let expected = if (5..=7).contains(&i) && j == 6 && (3..=9).contains(&k) {
                    1.0
                } else {
                    0.0
                };
                assert_eq!(mask[[i, j, k]], expected);
                let value =
                    a.get_source_term(0.25e-6, i as f64 * d, j as f64 * d, k as f64 * d, &grid);
                assert!((value - expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn curved_raster_matches_ray_plane_oracle() {
    let center = [0.00813, 0.00819, 0.00827];
    let grid = Grid::new(48, 40, 24, 0.3e-3, 0.4e-3, 0.7e-3).unwrap();
    let mut a = array(7, center, 1e-3, 0.91e-3, 3.7e-3, Some(0.005));
    a.set_focus_distance(Length::from_unit::<Meter>(0.02))
        .unwrap();
    let mask = a.create_mask(&grid);
    let t = 0.37e-6;
    let mut occupied = 0;
    for ix in 0..grid.nx {
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                let p = [
                    grid.origin[0] + ix as f64 * grid.dx,
                    grid.origin[1] + iy as f64 * grid.dy,
                    grid.origin[2] + iz as f64 * grid.dz,
                ];
                let mut weight = 0.0;
                let mut signal = 0.0;
                for i in 0..7 {
                    let theta = (i as f64 - 3.0) * 0.2;
                    let (s, c) = theta.sin_cos();
                    let ex = center[0] + 0.005 * s;
                    let ey = center[1] + 0.005 * (1.0 - c);
                    let mut hit = [p[0] - ex, p[1] - ey];
                    let normal = [-s, c];
                    let axis = if c.abs() / grid.dx >= s.abs() / grid.dy {
                        1
                    } else {
                        0
                    };
                    let delta = -(normal[0] * hit[0] + normal[1] * hit[1]) / normal[axis];
                    hit[axis] += delta;
                    let step = [grid.dx, grid.dy][axis];
                    if delta.abs() < step / 2.0
                        && (c * hit[0] + s * hit[1]).abs() <= 0.91e-3 / 2.0
                        && (p[2] - center[2]).abs() <= 3.7e-3 / 2.0
                    {
                        weight += 1.0;
                        signal +=
                            (TAU * 1e6 * (t - a.elements()[i].time_delay.in_unit::<Second>()))
                                .sin();
                    }
                }
                assert_eq!(mask[[ix, iy, iz]], weight, "cell {ix},{iy},{iz}");
                assert!((a.get_source_term(t, p[0], p[1], p[2], &grid) - signal).abs() < 2e-9);
                if weight > 0.0 {
                    occupied += 1;
                }
            }
        }
    }
    assert!(occupied > 0);
}
