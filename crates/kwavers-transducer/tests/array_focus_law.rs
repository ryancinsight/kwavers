use aequitas::systems::si::quantities::{Angle, Frequency, Length, Velocity};
use aequitas::systems::si::units::{Degree, Hertz, Meter, MeterPerSecond};
use kwavers_grid::Grid;
use kwavers_signal::{RectangularPulse, SineWave};
use kwavers_source::Source;
use kwavers_transducer::array_2d::{ArrayCurvature, TransducerArray2D, TransducerArray2DConfig};
use std::f64::consts::TAU;
use std::sync::Arc;

const SPEED: f64 = 1540.0;
const FREQUENCY: f64 = 5e6;
const PITCH: f64 = 0.3e-3;

fn array(count: usize, center: [f64; 3], curvature: ArrayCurvature) -> TransducerArray2D {
    let meters = Length::from_unit::<Meter>;
    let mut array = TransducerArray2D::new(
        TransducerArray2DConfig {
            number_elements: count,
            element_width: meters(0.1e-3),
            element_length: meters(0.1e-3),
            element_spacing: meters(PITCH),
            curvature,
            center_position: center.map(meters),
        },
        Velocity::from_unit::<MeterPerSecond>(SPEED),
        Frequency::from_unit::<Hertz>(FREQUENCY),
    )
    .unwrap();
    array.set_signal(Arc::new(SineWave::new(FREQUENCY, 1.0, 0.0)));
    array
}

fn check_waveforms(array: &TransducerArray2D, delays: &[f64], live: &[bool]) {
    // A grid spacing below the pitch isolates the contribution at each element center.
    let grid = Grid::new(8, 8, 8, 0.1e-3, 0.1e-3, 0.1e-3).unwrap();
    for ((position, delay), live) in array.element_positions().iter().zip(delays).zip(live) {
        let [x, y, z] = position.map(|coordinate| coordinate.in_unit::<Meter>());
        // Sample both carrier quadratures and an independent later time.
        for t in [0.0, 1.0 / (4.0 * FREQUENCY), 2.37e-6] {
            let actual = array.get_source_term(t, x, y, z, &grid);
            let expected = if *live {
                (TAU * FREQUENCY * (t - delay)).sin()
            } else {
                0.0
            };
            assert!(
                (actual - expected).abs() < 2e-9,
                "x={x:e}, t={t:e}, delay={delay:e}: {actual:e} != {expected:e}"
            );
        }
    }
}

fn check_pulse_arrival(array: &mut TransducerArray2D, delays: &[f64]) {
    let grid = Grid::new(8, 8, 8, 0.1e-3, 0.1e-3, 0.1e-3).unwrap();
    // 50 ns is a quarter carrier period. The pulse is 20 ns wide,
    // so any whole-period timing error missed by a sine is exposed.
    array.set_signal(Arc::new(
        RectangularPulse::new(FREQUENCY, 40e-9, 20e-9, 1.0).with_rise_fall_times(0.0, 0.0),
    ));
    for (position, &delay) in array.element_positions().iter().zip(delays) {
        let [x, y, z] = position.map(|coordinate| coordinate.in_unit::<Meter>());
        let sample = |offset| array.get_source_term(delay + offset, x, y, z, &grid);
        assert!((sample(50e-9) - 1.0).abs() < 2e-12);
        assert_eq!(sample(35e-9), 0.0);
        assert_eq!(sample(65e-9), 0.0);
    }
}

#[test]
fn focused_steered_array_has_equal_arrivals_at_target() {
    let center = [0.017, 0.003, 0.004];
    let depth = 0.02;
    for (count, curvature) in [
        (64, ArrayCurvature::Flat),
        (
            7,
            ArrayCurvature::Cylindrical {
                radius: Length::from_unit::<Meter>(0.004),
            },
        ),
        (1, ArrayCurvature::Flat),
    ] {
        for heading in [-10.0_f64, 0.0, 10.0] {
            let mut array = array(count, center, curvature);
            array
                .set_focus_distance(Length::from_unit::<Meter>(depth))
                .unwrap();
            array
                .set_steering_angle(Angle::from_unit::<Degree>(heading))
                .unwrap();
            let angle = heading.to_radians();
            let target = [
                center[0] + depth * angle.sin(),
                center[1] + depth * angle.cos(),
                center[2],
            ];
            let distances: Vec<_> = array
                .element_positions()
                .iter()
                .map(|position| {
                    let [x, y, z] = position.map(|coordinate| coordinate.in_unit::<Meter>());
                    (x - target[0]).hypot(y - target[1]).hypot(z - target[2])
                })
                .collect();
            let farthest = distances.iter().copied().fold(0.0, f64::max);
            let delays: Vec<_> = distances
                .into_iter()
                .map(|path| (farthest - path) / SPEED)
                .collect();
            check_waveforms(&array, &delays, &vec![true; count]);
            check_pulse_arrival(&mut array, &delays);
        }
    }
}

#[test]
fn far_focus_retains_plane_wave_slope_and_clear_restores_legacy_timing() {
    let center = [0.017, 0.003, 0.004];
    let count = 8;
    let heading = 20.0_f64;
    let mut array = array(count, center, ArrayCurvature::Flat);
    array
        .set_steering_angle(Angle::from_unit::<Degree>(heading))
        .unwrap();
    let slope = heading.to_radians().sin() / SPEED;
    let x: Vec<_> = array
        .element_positions()
        .iter()
        .map(|p| p[0].in_unit::<Meter>())
        .collect();
    let far_delays: Vec<_> = x.iter().map(|x_i| (x_i - x[0]) * slope).collect();
    let live = [false, true, true, false, true, true, true, true];
    array.set_active_elements(&live).unwrap();
    // A path-length subtraction at this range would round away the complete aperture.
    array
        .set_focus_distance(Length::from_unit::<Meter>(1e20))
        .unwrap();
    check_waveforms(&array, &far_delays, &live);
    array.clear_focus_distance();
    let plane_delays: Vec<_> = x.iter().map(|x_i| (x_i - x[count / 2]) * slope).collect();
    check_waveforms(&array, &plane_delays, &live);
}

#[test]
fn single_element_has_no_delay_at_smallest_positive_focus() {
    let mut array = array(1, [0.0; 3], ArrayCurvature::Flat);
    array
        .set_focus_distance(Length::from_unit::<Meter>(f64::from_bits(1)))
        .unwrap();
    check_waveforms(&array, &[0.0], &[true]);
}

#[test]
fn unrepresentable_focus_is_rejected_without_changing_waveforms() {
    let meters = Length::from_unit::<Meter>;
    let mut array = TransducerArray2D::new(
        TransducerArray2DConfig {
            number_elements: 2,
            element_width: meters(0.5e-3),
            element_length: meters(0.5e-3),
            element_spacing: meters(f64::MAX),
            curvature: ArrayCurvature::Flat,
            center_position: [meters(0.0); 3],
        },
        Velocity::from_unit::<MeterPerSecond>(SPEED),
        Frequency::from_unit::<Hertz>(FREQUENCY),
    )
    .unwrap();
    array.set_signal(Arc::new(SineWave::new(FREQUENCY, 1.0, 0.0)));
    array.set_focus_distance(meters(1.0)).unwrap();
    check_waveforms(&array, &[0.0, 0.0], &[true, true]);
    let error = array.set_focus_distance(meters(f64::MAX)).unwrap_err();
    assert!(error.contains("unrepresentable"));
    assert_eq!(array.focus_distance(), Some(meters(1.0)));
    check_waveforms(&array, &[0.0, 0.0], &[true, true]);

    let positions = array.element_positions();
    let error = array
        .set_center_position([meters(f64::MAX), meters(0.0), meters(0.0)])
        .unwrap_err();
    assert!(error.contains("unrepresentable"));
    assert_eq!(array.element_positions(), positions);
    check_waveforms(&array, &[0.0, 0.0], &[true, true]);
}

#[test]
fn representable_symmetric_large_geometry_retains_equal_delays() {
    let meters = Length::from_unit::<Meter>;
    let mut array = TransducerArray2D::new(
        TransducerArray2DConfig {
            number_elements: 2,
            element_width: meters(0.5e-3),
            element_length: meters(0.5e-3),
            element_spacing: meters(1e150),
            curvature: ArrayCurvature::Flat,
            center_position: [meters(0.0); 3],
        },
        Velocity::from_unit::<MeterPerSecond>(SPEED),
        Frequency::from_unit::<Hertz>(FREQUENCY),
    )
    .unwrap();
    array.set_signal(Arc::new(SineWave::new(FREQUENCY, 1.0, 0.0)));
    array.set_focus_distance(meters(1e150)).unwrap();
    check_waveforms(&array, &[0.0, 0.0], &[true, true]);
}
