use super::compound::PlaneWaveCompound;
use super::config::PlaneWaveCompoundingConfig;
use eunomia::Complex;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use leto::Array2;

#[test]
fn test_plane_wave_config_default() {
    let config = PlaneWaveCompoundingConfig::default();
    assert_eq!(config.num_angles, 11);
    assert!(config.angle_range > 0.0);
    assert!(config.frequency > 0.0);
}

#[test]
fn test_plane_wave_creation() {
    let config = PlaneWaveCompoundingConfig::default();
    let result = PlaneWaveCompound::new(config);
    let compounding = result.expect("valid plane-wave config");
    assert_eq!(compounding.num_angles(), 11);
    assert_eq!(compounding.dimensions(), (200, 80));
}

#[test]
fn test_angle_generation() {
    let config = PlaneWaveCompoundingConfig::default();
    let num_angles = config.num_angles;
    let compounding = PlaneWaveCompound::new(config).unwrap();
    let angles = compounding.get_angles();
    assert_eq!(angles.len(), num_angles);
    // First angle negative, last positive (symmetric sweep)
    if num_angles > 1 {
        assert!(
            angles[0] < 0.0,
            "First angle {} should be negative",
            angles[0]
        );
        assert!(
            angles[num_angles - 1] > 0.0,
            "Last angle {} should be positive",
            angles[num_angles - 1]
        );
    }
}

#[test]
fn test_apodization_windows() {
    for window in &["hann", "hamming", "blackman", "rect"] {
        let cfg = PlaneWaveCompoundingConfig {
            apodization: window.to_string(),
            ..Default::default()
        };
        let comp = PlaneWaveCompound::new(cfg).unwrap();
        let apod = comp.compute_apodization();
        assert!(!apod.is_empty());
        // All weights in [0, 1]
        for &w in &apod {
            assert!(
                (0.0..=1.0).contains(&w),
                "Window {window}: weight {w} out of [0, 1]"
            );
        }
    }
}

#[test]
fn test_plane_wave_field_generation() {
    let config = PlaneWaveCompoundingConfig::default();
    let compounding = PlaneWaveCompound::new(config).unwrap();
    let field = compounding.generate_plane_wave(0).unwrap();
    assert_eq!(field.shape()[0], compounding.num_axial);
    assert_eq!(field.shape()[1], compounding.num_lateral);
}

#[test]
fn test_beamforming() {
    let config = PlaneWaveCompoundingConfig::default();
    let num_elements = config.num_elements;
    let compounding = PlaneWaveCompound::new(config).unwrap();

    let received = Array2::from_elem((num_elements, 512), Complex::new(1.0, 0.0));

    let beamformed = compounding.beamform_angle(0, &received).unwrap();
    assert_eq!(
        beamformed.shape(),
        [compounding.num_axial, compounding.num_lateral]
    );

    let wrong_rows = Array2::from_elem((num_elements - 1, 512), Complex::new(1.0, 0.0));
    assert!(compounding.beamform_angle(0, &wrong_rows).is_err());
}

/// The steered field must be `exp(j k (x sin θ + z cos θ))` (issue #1298):
/// its phase advances by `k sin θ·Δx` laterally and `k cos θ·Δz` axially, so
/// `|k_vec| = k` and the propagation angle is θ.
#[test]
fn steered_field_has_wave_vector_k_sin_cos() {
    let compounding = PlaneWaveCompound::new(PlaneWaveCompoundingConfig::default()).unwrap();
    let angle_idx = compounding.num_angles() - 1;
    let theta = compounding.get_angles()[angle_idx].to_radians();
    let field = compounding.generate_plane_wave(angle_idx).unwrap();
    let k = compounding.wavenumber;
    let (ai, li) = (40, compounding.num_lateral / 2);
    let (dx, dz) = (
        compounding.config.lateral_step,
        compounding.config.axial_step,
    );

    let along_x = (field[[ai, li + 1]] / field[[ai, li]]).arg();
    let along_z = (field[[ai + 1, li]] / field[[ai, li]]).arg();
    let wrap = |phase: f64| Complex::from_polar(1.0, phase).arg();
    assert!((along_x - wrap(k * theta.sin() * dx)).abs() < 1e-9);
    assert!((along_z - wrap(k * theta.cos() * dz)).abs() < 1e-9);
}

/// Delay-and-sum compounding of a point scatterer (Montaldo et al. 2009,
/// §II, eq. 1). Element `e`'s I/Q echo for angle θ peaks at
/// `τ = (x_s sin θ + z_s cos θ + lead)/c + √((x_s − x_e)² + z_s²)/c` with
/// phase `exp(−j ω τ)`. Every angle image must focus at the scatterer and
/// the angle images must add in phase there (`|Σ|/N ≈ 1`); the former
/// per-pixel phase model compounded to `|Σ|/N ≈ 0.2` (issue #1298).
#[test]
fn compounding_focuses_point_scatterer_coherently() {
    let config = PlaneWaveCompoundingConfig {
        num_angles: 5,
        angle_range: 10.0,
        num_elements: 64,
        element_spacing: 0.3e-3,
        aperture_size: 6.0e-3,
        lateral_step: 0.1e-3,
        depth: 25.0e-3,
        axial_step: 0.1e-3,
        apodization: "rect".to_owned(),
        ..Default::default()
    };
    let (c, f0, fs) = (
        config.sound_speed,
        config.frequency,
        config.sampling_frequency,
    );
    let mut compounding = PlaneWaveCompound::new(config.clone()).unwrap();
    let (ai_s, li_s) = (200, 35);
    let (xs, zs) = compounding.pixel_position(ai_s, li_s);
    let half_span = (config.num_elements as f64 - 1.0) / 2.0 * config.element_spacing;
    let sigma_t = 0.6 / f0;
    let n_samples = 1600;

    let fields: Vec<_> = compounding
        .get_angles()
        .iter()
        .map(|deg| {
            let (sin_t, cos_t) = deg.to_radians().sin_cos();
            let tx = (xs * sin_t + zs * cos_t + half_span * sin_t.abs()) / c;
            let mut iq =
                Array2::from_elem((config.num_elements, n_samples), Complex::new(0.0, 0.0));
            for e in 0..config.num_elements {
                let x_e = compounding.element_position(e);
                let tau = tx + (xs - x_e).hypot(zs) / c;
                for n in 0..n_samples {
                    let dt = n as f64 / fs - tau;
                    let env = (-(dt * dt) / (2.0 * sigma_t * sigma_t)).exp();
                    iq[[e, n]] = Complex::from_polar(env, -std::f64::consts::TAU * f0 * tau);
                }
            }
            iq
        })
        .collect();

    compounding.process_frame(&fields).unwrap();
    let image = compounding.compounded_image();
    let mut best = (0, 0, 0.0);
    for ([i, j], v) in image.indexed_iter() {
        if v.norm() > best.2 {
            best = (i, j, v.norm());
        }
    }
    assert!(
        best.0.abs_diff(ai_s) <= 1 && best.1.abs_diff(li_s) <= 1,
        "compounded peak at ({}, {}), scatterer at ({ai_s}, {li_s})",
        best.0,
        best.1
    );
    let gain = image[[ai_s, li_s]].norm() / compounding.num_angles() as f64;
    assert!(
        gain > 0.9,
        "coherent compounding |Σ|/N = {gain}, expected ≈ 1"
    );
}

#[test]
fn test_frame_rate_estimate() {
    let config = PlaneWaveCompoundingConfig::default();
    let num_angles = config.num_angles;
    let compounding = PlaneWaveCompound::new(config).unwrap();
    let (speedup, fps) = compounding.frame_rate_estimate();

    assert_eq!(speedup, num_angles as f64);
    assert!(fps > 30.0, "fps {fps} should exceed focused-beam baseline");
}

#[test]
fn test_process_frame() {
    let config = PlaneWaveCompoundingConfig::default();
    let num_angles = config.num_angles;
    let num_elements = config.num_elements;
    let mut compounding = PlaneWaveCompound::new(config).unwrap();

    let received_fields: Vec<_> = (0..num_angles)
        .map(|_| Array2::from_elem((num_elements, 512), Complex::new(1.0, 0.0)))
        .collect();

    let image = compounding.process_frame(&received_fields).unwrap();
    assert_eq!(image.shape()[0], compounding.num_axial);
    assert_eq!(image.shape()[1], compounding.num_lateral);

    // Display image must be normalized to [0, 1]
    for &v in image.iter() {
        assert!((0.0..=1.0).contains(&v), "Display pixel {v} out of [0, 1]");
    }
}

#[test]
fn test_thermal_acoustic_config_uses_plane_wave_geometry() {
    let plane_wave = PlaneWaveCompoundingConfig {
        sound_speed: SOUND_SPEED_WATER_SIM,
        aperture_size: 0.012,
        lateral_step: 0.001,
        element_spacing: 0.0005,
        depth: 0.020,
        axial_step: 0.002,
        ..Default::default()
    };
    let compounding = PlaneWaveCompound::new(plane_wave.clone()).unwrap();

    let thermal = compounding.config();

    assert_eq!(thermal.nx, 12);
    assert_eq!(thermal.ny, 1);
    assert_eq!(thermal.nz, 10);
    assert_eq!(thermal.dx, plane_wave.lateral_step);
    assert_eq!(thermal.dy, plane_wave.element_spacing);
    assert_eq!(thermal.dz, plane_wave.axial_step);
    assert_eq!(thermal.c_ref, plane_wave.sound_speed);
    assert_eq!(
        thermal.dt,
        0.3 * plane_wave.element_spacing / plane_wave.sound_speed
    );
}

/// Pixels beside the aperture near the surface, `x < −hs − z·cot θ`, lie
/// ahead of the first fired element's wavefront, so their transmit arrival is
/// negative (Montaldo et al. 2009, §II, eq. 1). `transmit_delay` must report
/// that signed time, not 0, and beamforming must read the round trip
/// `τ_tx + r/c`, not the receive-only sample `r/c` the former `max(0)` clamp
/// selected. The channel data here holds a pulse only at each element's
/// receive-only delay to the test pixel, so the clamped beamformer returned
/// `|s| ≈ 1` there.
#[test]
fn pixels_ahead_of_the_first_wavefront_are_not_filled_with_receive_only_values() {
    let config = PlaneWaveCompoundingConfig {
        num_angles: 2,
        angle_range: 20.0,
        num_elements: 16,
        element_spacing: 0.3e-3,
        aperture_size: 12.0e-3,
        lateral_step: 0.25e-3,
        depth: 2.0e-3,
        axial_step: 0.1e-3,
        apodization: "rect".to_owned(),
        ..Default::default()
    };
    let (c, f0, fs) = (
        config.sound_speed,
        config.frequency,
        config.sampling_frequency,
    );
    let compounding = PlaneWaveCompound::new(config.clone()).unwrap();
    let half_span = (config.num_elements as f64 - 1.0) / 2.0 * config.element_spacing;
    let sigma_t = 0.4 / f0;
    let n_samples = 256;
    let last = compounding.num_lateral - 1;

    // (angle index, lateral index): −20° unlit on the right, +20° on the left.
    for (angle_idx, li) in [(0, last - 1), (1, 1)] {
        let ai = 2;
        let theta = compounding.get_angles()[angle_idx].to_radians();
        let (x, z) = compounding.pixel_position(ai, li);
        assert!(x.abs() - half_span > z / theta.tan().abs(), "pixel is lit");

        let expected = (x * theta.sin() + z * theta.cos() + half_span * theta.sin().abs()) / c;
        let tx = compounding.transmit_delay(theta, x, z);
        assert!(tx < 0.0, "transmit delay {tx} should be negative");
        assert!((tx - expected).abs() < 1e-15, "{tx} != {expected}");
        assert!(-tx > 6.0 * sigma_t, "test pulse must clear |τ_tx|");

        let mut iq = Array2::from_elem((config.num_elements, n_samples), Complex::new(0.0, 0.0));
        for e in 0..config.num_elements {
            let receive_only = (x - compounding.element_position(e)).hypot(z) / c;
            for n in 0..n_samples {
                let dt = n as f64 / fs - receive_only;
                let env = (-(dt * dt) / (2.0 * sigma_t * sigma_t)).exp();
                iq[[e, n]] = Complex::from_polar(env, -std::f64::consts::TAU * f0 * receive_only);
            }
        }

        let image = compounding.beamform_angle(angle_idx, &iq).unwrap();
        assert!(
            image[[ai, li]].norm() < 0.05,
            "angle {angle_idx}: pixel ({ai}, {li}) took the receive-only echo, |s| = {}",
            image[[ai, li]].norm()
        );
    }
}
