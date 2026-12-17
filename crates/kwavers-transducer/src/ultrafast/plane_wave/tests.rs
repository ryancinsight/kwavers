//! Tests for plane wave delay calculation.

use super::config::UltrafastPlaneWaveConfig;
use super::processor::UltrafastPlaneWave;
use aequitas::systems::si::quantities::{Angle, Dimensionless, Length, Velocity};
use aequitas::systems::si::units::{Meter, MeterPerSecond, Radian};
use eunomia::assert_relative_eq;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use leto::Array1;
use std::f64::consts::PI;

fn meters(value: f64) -> Length<f64> {
    Length::from_unit::<Meter>(value)
}

fn radians(value: f64) -> Angle<f64> {
    Angle::from_unit::<Radian>(value)
}

#[test]
fn test_plane_wave_transmission_delays() {
    let positions = vec![-0.002, -0.001, 0.0, 0.001, 0.002];
    let config = UltrafastPlaneWaveConfig {
        element_positions: positions.into_iter().map(meters).collect(),
        sound_speed: Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        ..Default::default()
    };
    let pw = UltrafastPlaneWave::new(config);

    let delays_0deg = pw.transmission_delays(radians(0.0)).unwrap();
    assert_eq!(delays_0deg.len(), 5);
    for &delay in delays_0deg.iter() {
        assert_relative_eq!(delay, 0.0, epsilon = 1e-12);
    }

    let theta = 5.0 * PI / 180.0;
    let delays_5deg = pw.transmission_delays(radians(theta)).unwrap();
    assert_eq!(delays_5deg.len(), 5);

    // A wave tilted toward +x reaches the +x elements later, so they fire
    // later (the pre-#1353 law, −x·sinθ/c, launched the mirror angle −θ).
    let expected_delay_per_mm = theta.sin() / SOUND_SPEED_TISSUE;
    assert_relative_eq!(
        delays_5deg[1] - delays_5deg[0],
        expected_delay_per_mm * 0.001,
        epsilon = 1e-9
    );
}

#[test]
fn test_beamforming_delays() {
    let positions = vec![-0.001, 0.0, 0.001];
    let config = UltrafastPlaneWaveConfig {
        element_positions: positions.into_iter().map(meters).collect(),
        sound_speed: Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        ..Default::default()
    };
    let pw = UltrafastPlaneWave::new(config);

    let delays = pw
        .beamforming_delays(meters(0.0), meters(0.02), radians(0.0))
        .unwrap();
    assert_eq!(delays.len(), 3);

    // Broadside round trip: down z, back along √(x_e² + z²) (Montaldo 2009, §II).
    for (&delay, x_e) in delays.iter().zip([-0.001_f64, 0.0, 0.001]) {
        let expected = (0.02 + x_e.hypot(0.02)) / SOUND_SPEED_TISSUE;
        assert_relative_eq!(delay, expected, epsilon = 1e-15);
    }
}

#[test]
fn test_apodization_weights() {
    let positions: Vec<Length<f64>> = (0..128)
        .map(|i| meters((i as f64 - 63.5) * 0.00011))
        .collect();
    let config = UltrafastPlaneWaveConfig {
        element_positions: positions,
        f_number: Some(Dimensionless::from_base(1.5)),
        ..Default::default()
    };
    let pw = UltrafastPlaneWave::new(config);

    let weights = pw.apodization_weights(meters(0.0), meters(0.02)).unwrap();
    assert_eq!(weights.len(), 128);

    let max_weight = weights.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    assert_relative_eq!(max_weight, 1.0, epsilon = 2e-4);

    assert_relative_eq!(weights[0], weights[127], epsilon = 1e-6);
    assert_relative_eq!(weights[10], weights[117], epsilon = 1e-6);
}

#[test]
fn test_functional_ultrasound_config() {
    let positions: Vec<Length<f64>> = (0..128)
        .map(|i| meters((i as f64 - 63.5) * 0.00011))
        .collect();
    let pw = UltrafastPlaneWave::functional_ultrasound(positions);

    assert_eq!(pw.num_angles(), 11);

    let angles = pw.angles();
    assert_relative_eq!(
        angles[0].in_unit::<Radian>(),
        -10.0_f64.to_radians(),
        epsilon = 1e-12
    );
    assert_relative_eq!(
        angles[10].in_unit::<Radian>(),
        10.0_f64.to_radians(),
        epsilon = 1e-12
    );

    let frame_rate = pw.compounded_frame_rate(
        aequitas::systems::si::quantities::Frequency::from_base(5500.0),
    );
    assert_relative_eq!(frame_rate.into_base(), 500.0, epsilon = 0.1);
}

#[test]
fn test_delay_surface() {
    let positions = vec![-0.001, 0.0, 0.001];
    let config = UltrafastPlaneWaveConfig {
        element_positions: positions.into_iter().map(meters).collect(),
        sound_speed: Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        ..Default::default()
    };
    let pw = UltrafastPlaneWave::new(config);

    let x_pixels = Array1::from_vec(3, vec![meters(-0.005), meters(0.0), meters(0.005)]).unwrap();
    let y_pixels = Array1::from_vec(2, vec![meters(0.01), meters(0.02)]).unwrap();

    let surface = pw
        .delay_surface(&x_pixels, &y_pixels, radians(0.0))
        .unwrap();
    assert_eq!(surface.shape(), [3, 6]);

    // Element 1 (x_e = 0) and pixel 1 (x = 0, z = 10 mm): round trip 2z/c.
    let z = 0.01;
    assert_relative_eq!(
        surface[[1, 1]],
        2.0 * z / SOUND_SPEED_TISSUE,
        epsilon = 1e-15
    );
    // Every column uses its own pixel position.
    for (pixel, (x, z)) in [(0, (-0.005, 0.01)), (2, (0.005, 0.01)), (5, (0.005, 0.02))] {
        let column = pw
            .beamforming_delays(meters(x), meters(z), radians(0.0))
            .unwrap();
        for element in 0..3 {
            assert_relative_eq!(surface[[element, pixel]], column[element], epsilon = 1e-15);
        }
    }
}

/// Montaldo et al. (2009) §II round-trip delays for θ = 10°, 128 elements over
/// ±9.6 mm and c = 1540 m/s. Before #1353 the delays omitted the receive leg
/// and ignored the pixel's lateral position (≈ 10.6–15.0 µs for both pixels).
#[test]
fn test_beamforming_delays_include_receive_leg_and_pixel_position() {
    let positions = (0..128).map(|i| meters(-9.6e-3 + 19.2e-3 * f64::from(i) / 127.0));
    let pw = UltrafastPlaneWave::new(UltrafastPlaneWaveConfig {
        element_positions: positions.collect(),
        sound_speed: Velocity::from_unit::<MeterPerSecond>(1540.0),
        ..Default::default()
    });
    let theta = radians(10.0_f64.to_radians());
    for ((x, z), (low, high)) in [
        ((0.0, 0.02), (25.78e-6, 27.20e-6)),
        ((0.005, 0.02), (26.34e-6, 29.43e-6)),
    ] {
        let delays = pw.beamforming_delays(meters(x), meters(z), theta).unwrap();
        let min = delays.iter().copied().fold(f64::INFINITY, f64::min);
        let max = delays.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_relative_eq!(min, low, epsilon = 0.01e-6);
        assert_relative_eq!(max, high, epsilon = 0.01e-6);
        let receive = pw.reception_delays(meters(x), meters(z), theta).unwrap();
        let transmit = (x * theta.into_base().sin() + z * theta.into_base().cos()) / 1540.0;
        for (total, leg) in delays.iter().zip(receive.iter()) {
            assert_relative_eq!(*total, transmit + leg, epsilon = 1e-15);
        }
    }
}
