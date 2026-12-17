//! Signed transmit-delay contract of the imaging DAS kernel.
//!
//! A steered plane wave reaches pixels beside the aperture before its first
//! element fires, so their transmit arrival `τ_tx` is negative on the record's
//! time axis while the round trip `τ_tx + ‖r_p − r_s‖/c` is not (Montaldo et
//! al. 2009, IEEE UFFC 56(3), §II, eq. 1). The kernel indexes the record by the
//! round trip alone.

use super::*;
use eunomia::Complex64;
use leto::{Array1, Array2};

/// Sound speed \[m/s\] and sampling rate \[Hz\] chosen so that 3 mm is 2 µs
/// one way and one sample is 0.1 µs.
const C: f64 = 1500.0;
const FS: f64 = 10.0e6;

fn one_sensor_at_origin() -> Array2<f64> {
    Array2::from_shape_vec((1, 3), vec![0.0, 0.0, 0.0]).unwrap()
}

fn pixel_at_depth(z: f64) -> Array2<f64> {
    Array2::from_shape_vec((1, 3), vec![0.0, 0.0, z]).unwrap()
}

fn config() -> ImagingDasConfig {
    ImagingDasConfig::new(C, FS, ImagingDasApodization::Rectangular).unwrap()
}

/// `τ_tx = −1 µs` and a 2 µs receive leg give a 1 µs round trip, sample 10 of
/// a ramp record whose sample `n` holds `n`. The former kernel rejected the
/// negative transmit delay outright.
#[test]
fn negative_transmit_delay_indexes_the_round_trip_sample() {
    let ramp: Vec<f64> = (0..32).map(f64::from).collect();
    let data = Array2::from_shape_vec((1, 32), ramp).unwrap();
    let delays = Array1::from_vec([1], vec![-1.0e-6]).unwrap();

    let image = beamform_image_das_with_transmit_delays(
        data.view(),
        one_sensor_at_origin().view(),
        pixel_at_depth(3.0e-3).view(),
        delays.view(),
        &config(),
    )
    .unwrap();

    assert!((image[0] - 10.0).abs() < 1e-9, "got {}", image[0]);
}

/// The complex kernel rephases by the signed round trip `τ = 1 µs`, not by the
/// receive leg alone: with `f₀ = 1.25 MHz`, `exp(j 2π f₀ τ) = exp(j 2.5π) = j`,
/// whereas the 2 µs receive leg would give `exp(j 5π) = −1`.
#[test]
fn complex_negative_transmit_delay_rephases_by_the_round_trip() {
    let data = Array2::from_elem((1, 32), Complex64::new(1.0, 0.0));
    let delays = Array1::from_vec([1], vec![-1.0e-6]).unwrap();

    let image = beamform_complex_image_das_with_transmit_delays(
        data.view(),
        one_sensor_at_origin().view(),
        pixel_at_depth(3.0e-3).view(),
        delays.view(),
        &config(),
        1.25e6,
    )
    .unwrap();

    assert!(
        (image[0] - Complex64::new(0.0, 1.0)).norm() < 1e-9,
        "got {}",
        image[0]
    );
}

/// A pixel whose round trip ends before the record starts for every sensor
/// gets no samples, so it is zero rather than an error or a clamped read.
#[test]
fn round_trip_before_the_record_leaves_the_pixel_zero() {
    let data = Array2::from_elem((1, 32), 1.0);
    let delays = Array1::from_vec([1], vec![-5.0e-6]).unwrap();

    let image = beamform_image_das_with_transmit_delays(
        data.view(),
        one_sensor_at_origin().view(),
        pixel_at_depth(3.0e-3).view(),
        delays.view(),
        &config(),
    )
    .unwrap();

    assert_eq!(image[0], 0.0);
}
