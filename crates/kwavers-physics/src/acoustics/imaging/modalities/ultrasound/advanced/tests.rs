//! Tests for advanced ultrasound imaging techniques

use super::*;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use leto::Array3;

#[test]
fn test_synthetic_aperture_config() {
    let config = SyntheticApertureConfig::default();
    assert_eq!(config.num_tx_elements, 64);
    assert_eq!(config.num_rx_elements, 64);
    assert!((config.sound_speed - SOUND_SPEED_TISSUE).abs() < 1e-6);
}

#[test]
fn test_plane_wave_config() {
    let config = UltrasoundPlaneWaveConfig::default();
    assert_eq!(config.tx_angle, 0.0);
    assert_eq!(config.num_elements, 64);
    assert!((config.frequency - 5.0 * MHZ_TO_HZ).abs() < 1e-6);
}

#[test]
fn test_chirp_generation() {
    let config = CodedExcitationConfig {
        code: ExcitationCode::Chirp {
            start_freq: 2.0 * MHZ_TO_HZ,
            end_freq: 8.0 * MHZ_TO_HZ,
            length: 100,
        },
        sound_speed: SOUND_SPEED_TISSUE,
        sampling_frequency: 20.0 * MHZ_TO_HZ,
    };

    let processor = CodedExcitationProcessor::new(config);
    let code = processor.generate_code();

    assert_eq!(code.len(), 100);
    assert!(code.iter().any(|&x| x.norm() > 0.0));
}

#[test]
fn test_barker_generation() {
    let config = CodedExcitationConfig {
        code: ExcitationCode::Barker { length: 7 },
        sound_speed: SOUND_SPEED_TISSUE,
        sampling_frequency: 20.0 * MHZ_TO_HZ,
    };

    let processor = CodedExcitationProcessor::new(config);
    let code = processor.generate_code();

    assert_eq!(code.len(), 7);
    for &val in code.iter() {
        assert!((val.re - 1.0).abs() < 1e-6 || (val.re + 1.0).abs() < 1e-6);
        assert!(val.im.abs() < 1e-6);
    }
}

#[test]
fn test_snr_improvement_calculation() {
    let config = CodedExcitationConfig {
        code: ExcitationCode::Chirp {
            start_freq: 2.0 * MHZ_TO_HZ,
            end_freq: 8.0 * MHZ_TO_HZ,
            length: 100,
        },
        sound_speed: SOUND_SPEED_TISSUE,
        sampling_frequency: 20.0 * MHZ_TO_HZ,
    };

    let processor = CodedExcitationProcessor::new(config);
    let snr_improvement = processor.theoretical_snr_improvement();

    assert!((snr_improvement - 10.0).abs() < 1e-6);
}

#[test]
fn test_plane_wave_compounding() {
    let base_config = UltrasoundPlaneWaveConfig::default();
    let angles = vec![-10.0f64.to_radians(), 0.0, 10.0f64.to_radians()];
    let compounding = PlaneWaveCompounding::new(&angles, base_config);

    let height = 100;
    let width = 100;
    let mut images = Array3::<f64>::zeros((angles.len(), height, width));

    for angle in 0..angles.len() {
        for i in 0..height {
            for j in 0..width {
                images[[angle, i, j]] = (angle + 1) as f64;
            }
        }
    }

    let compounded = compounding.compound(&images);

    assert_eq!(compounded.shape()[0], height);
    assert_eq!(compounded.shape()[1], width);

    assert!((compounded[[50, 50]] - 2.0).abs() < 1e-6);
}

/// A point scatterer imaged with a 10° plane wave must focus at its true
/// position. Its echo reaches element `x_e` at
/// `t = (x₀ sin θ + z₀ cos θ + √((x₀ − x_e)² + z₀²))/c` (Montaldo et al. 2009,
/// §II, eq. 1); a receive-leg-only beamformer misplaces it axially and smears
/// it with the steering angle (issue #1847, the bug #1353 fixed in
/// `UltrafastPlaneWave`).
#[test]
fn plane_wave_point_scatterer_focuses_at_true_position_when_steered() {
    let config = UltrasoundPlaneWaveConfig {
        tx_angle: 10.0_f64.to_radians(),
        ..UltrasoundPlaneWaveConfig::default()
    };
    let (c, fs, f0) = (
        config.sound_speed,
        config.sampling_frequency,
        config.frequency,
    );
    let n_elements = config.num_elements;
    let (x0, z0) = (2.0e-3, 20.0e-3);
    let (sin_t, cos_t) = config.tx_angle.sin_cos();

    let n_samples = 2048;
    let sigma_t = 0.6 / f0;
    let mut rf = leto::Array2::<f64>::zeros([n_samples, n_elements]);
    for e in 0..n_elements {
        let x_e = (e as f64 - (n_elements - 1) as f64 / 2.0) * config.element_spacing;
        let arrival = (x0 * sin_t + z0 * cos_t + (x0 - x_e).hypot(z0)) / c;
        for s in 0..n_samples {
            let tau = s as f64 / fs - arrival;
            rf[[s, e]] = (-(tau * tau) / (2.0 * sigma_t * sigma_t)).exp()
                * (std::f64::consts::TAU * f0 * tau).cos();
        }
    }

    // 6 mm × 6 mm grid at 0.1 mm around the scatterer
    let n = 61;
    let step = 0.1e-3;
    let mut grid = Array3::<f64>::zeros((2, n, n));
    for i in 0..n {
        for j in 0..n {
            grid[[0, i, j]] = x0 + (j as f64 - 30.0) * step;
            grid[[1, i, j]] = z0 + (i as f64 - 30.0) * step;
        }
    }

    let image = PlaneWaveReconstruction::new(config).reconstruct(&rf, &grid);
    let mut best = (0, 0, f64::NEG_INFINITY);
    for i in 0..n {
        for j in 0..n {
            if image[[i, j]] > best.2 {
                best = (i, j, image[[i, j]]);
            }
        }
    }
    let (dx, dz) = (
        grid[[0, best.0, best.1]] - x0,
        grid[[1, best.0, best.1]] - z0,
    );
    assert!(
        dx.abs() <= 0.2e-3 && dz.abs() <= 0.1e-3,
        "peak offset ({dx:.2e}, {dz:.2e}) m from the scatterer"
    );
    // all elements add in phase at the scatterer: |Σ| ≈ N·pulse peak
    assert!(
        best.2 > 0.9 * n_elements as f64,
        "peak {} below coherent sum of {n_elements} elements",
        best.2
    );
}
