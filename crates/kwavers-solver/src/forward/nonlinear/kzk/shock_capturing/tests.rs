use super::*;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::constants::tissue_acoustics::B_OVER_A_SOFT_TISSUE;

#[test]
fn test_shock_capture_creation() {
    let config = ShockCapturingConfig::default();
    let _capture = ShockCapture::new(config);
}

#[test]
fn test_no_shock_detection_smooth_field() {
    let config = ShockCapturingConfig {
        gradient_threshold: 1e6,
        harmonic_threshold: 0.01,
        ..Default::default()
    };
    let capture = ShockCapture::new(config);

    let mut pressure = leto::Array2::zeros((64, 64));
    for i in 0..64 {
        for j in 0..64 {
            let x = (i as f64 - 32.0) / 10.0;
            let y = (j as f64 - 32.0) / 10.0;
            pressure[[i, j]] = 100.0 * (-0.5 * (x * x + y * y)).exp();
        }
    }

    let result = capture
        .detect_shock(
            &pressure,
            0.001,
            0.001,
            SOUND_SPEED_TISSUE,
            B_OVER_A_SOFT_TISSUE,
            MHZ_TO_HZ,
        )
        .unwrap();
    assert!(result.max_gradient < config.gradient_threshold);
}

#[test]
fn test_shock_detection_steep_gradient() {
    let config = ShockCapturingConfig {
        gradient_threshold: 1e3,
        ..Default::default()
    };
    let capture = ShockCapture::new(config);

    let mut pressure = leto::Array2::zeros((64, 64));
    for i in 0..64 {
        for j in 0..64 {
            pressure[[i, j]] = if j < 32 { 1000.0 } else { -1000.0 };
        }
    }

    let result = capture
        .detect_shock(
            &pressure,
            0.001,
            0.001,
            SOUND_SPEED_TISSUE,
            B_OVER_A_SOFT_TISSUE,
            MHZ_TO_HZ,
        )
        .unwrap();
    assert!(result.shock_detected);
    assert!(result.max_gradient > 0.0);
}

#[test]
fn test_artificial_viscosity_generation() {
    let config = ShockCapturingConfig::default();
    let capture = ShockCapture::new(config);

    let mut pressure = leto::Array2::zeros((64, 64));
    for i in 0..64 {
        for j in 0..64 {
            pressure[[i, j]] = ((i as f64) * (j as f64)).sin() * 100.0;
        }
    }

    let q_av = capture
        .artificial_viscosity(&pressure, 0.001, 0.001, 1000.0, SOUND_SPEED_TISSUE)
        .unwrap();
    assert_eq!(q_av.shape(), [64, 64]);
}

#[test]
fn test_shock_filter_application() {
    let config = ShockCapturingConfig::default();
    let capture = ShockCapture::new(config);

    let mut pressure = leto::Array2::zeros((64, 64));
    for i in 0..64 {
        for j in 0..64 {
            pressure[[i, j]] = if j < 32 { 1000.0 } else { -1000.0 };
        }
    }

    let result = capture
        .detect_shock(
            &pressure,
            0.001,
            0.001,
            SOUND_SPEED_TISSUE,
            B_OVER_A_SOFT_TISSUE,
            MHZ_TO_HZ,
        )
        .unwrap();

    capture.shock_filter(&mut pressure, &result, 3).unwrap();
}

#[test]
fn test_history_recording() {
    let config = ShockCapturingConfig::default();
    let mut capture = ShockCapture::new(config);

    let result = ShockDetectionResult {
        shock_detected: true,
        shock_location: Some(32),
        max_gradient: 5000.0,
        ..Default::default()
    };

    capture.record_result(result.clone());
    assert_eq!(capture.history().len(), 1);
    assert!(capture.history()[0].shock_detected);

    capture.clear_history();
    assert_eq!(capture.history().len(), 0);
}

#[test]
fn test_config_validation() {
    let config = ShockCapturingConfig::default();
    assert!(config.gradient_threshold > 0.0);
    assert!(config.viscosity_coefficient >= 0.0);
    assert!(config.viscosity_coefficient <= 1.0);
}

/// A pure sine at the fundamental has zero energy at all harmonics.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_harmonic_ratios_pure_sine_is_zero() {
    let config = ShockCapturingConfig {
        num_harmonics: 3,
        ..Default::default()
    };
    let capture = ShockCapture::new(config);

    // Spatial axial line: 16 whole wavelengths over the record.
    let nz = 256;
    let nx = 5;
    let f0 = MHZ_TO_HZ;
    let c0 = SOUND_SPEED_TISSUE;
    let dz = c0 / f0 / 16.0;
    let mut pressure = leto::Array2::zeros((nx, nz));
    for z in 0..nz {
        let val = (TWO_PI * f0 * z as f64 * dz / c0).sin() * 1000.0;
        for x in 0..nx {
            pressure[[x, z]] = val;
        }
    }

    let ratios = capture
        .compute_harmonic_ratios(&pressure, f0, dz, c0)
        .unwrap();
    assert!(!ratios.is_empty(), "harmonic bins must be in range");

    for (n, &r) in ratios.iter().enumerate() {
        assert!(
            r < 0.01,
            "harmonic {} ratio should be ~0 for pure sine, got {:.4e}",
            n + 2,
            r
        );
    }
}

/// Synthesised signal with known second harmonic amplitude yields correct ratio.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_harmonic_ratios_known_second_harmonic() {
    let config = ShockCapturingConfig {
        num_harmonics: 3,
        ..Default::default()
    };
    let capture = ShockCapture::new(config);

    // Spatial axial line: 20 whole wavelengths over 512 samples.
    let nz = 512;
    let nx = 5;
    let f0 = MHZ_TO_HZ;
    let c0 = SOUND_SPEED_TISSUE;
    let dz = 20.0 * c0 / f0 / nz as f64;
    let a1 = 1000.0_f64;
    let a2 = 200.0_f64;

    let mut pressure = leto::Array2::zeros((nx, nz));
    for z in 0..nz {
        let phase = TWO_PI * f0 * z as f64 * dz / c0;
        let val = a1 * phase.sin() + a2 * (2.0 * phase).sin();
        for x in 0..nx {
            pressure[[x, z]] = val;
        }
    }

    let ratios = capture
        .compute_harmonic_ratios(&pressure, f0, dz, c0)
        .unwrap();

    assert!(!ratios.is_empty(), "should produce at least one ratio");
    let expected_r2 = a2 / a1;
    let measured_r2 = ratios[0];
    let err = (measured_r2 - expected_r2).abs();
    assert!(
        err < 0.02,
        "second harmonic ratio: expected {:.3}, got {:.3} (err={:.2e})",
        expected_r2,
        measured_r2,
        err
    );
}

/// Zero pressure field returns empty ratios.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_harmonic_ratios_zero_field_returns_empty() {
    let config = ShockCapturingConfig::default();
    let capture = ShockCapture::new(config);

    let pressure = leto::Array2::zeros((8, 128));
    let ratios = capture
        .compute_harmonic_ratios(&pressure, MHZ_TO_HZ, 1e-4, SOUND_SPEED_TISSUE)
        .unwrap();
    assert!(ratios.is_empty(), "zero field should yield empty ratios");
}

/// Invalid frequency (zero) returns empty ratios without error.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_harmonic_ratios_invalid_frequency_returns_empty() {
    let config = ShockCapturingConfig::default();
    let capture = ShockCapture::new(config);

    let mut pressure = leto::Array2::zeros((8, 64));
    pressure[[4, 10]] = 1.0;
    let ratios = capture
        .compute_harmonic_ratios(&pressure, 0.0, 1e-4, SOUND_SPEED_TISSUE)
        .unwrap();
    assert!(ratios.is_empty());
}

/// #1427 regression: a physically scaled axial line (f₀ = 1 MHz, dz = 0.1 mm,
/// c₀ = 1540 m/s) must reach the harmonic analysis through `detect_shock`.
///
/// The fundamental sits at spatial bin k₀ = f₀·N·dz/c₀ (Hamilton & Blackstock
/// 1998 §4.3: a spatial record of length N·dz holds N·dz/λ cycles, λ = c₀/f₀).
/// Dropping c₀ puts k₀ at 25 600 ≥ N/2 and empties the ratios.
#[test]
fn detect_shock_harmonics_use_spatial_wavenumber_bin() {
    let capture = ShockCapture::new(ShockCapturingConfig {
        gradient_threshold: f64::INFINITY,
        num_harmonics: 3,
        ..Default::default()
    });
    let f0 = MHZ_TO_HZ;
    let c0 = 1540.0;
    // 16 whole wavelengths in nz = 256 samples: dz = λ/16 ≈ 0.096 mm.
    let nz = 256;
    let dz = c0 / f0 / 16.0;
    let (a1, a2) = (1.0e5_f64, 3.0e4_f64);
    let mut pressure = leto::Array2::zeros((5, nz));
    for z in 0..nz {
        let phase = TWO_PI * f0 * z as f64 * dz / c0;
        for x in 0..5 {
            pressure[[x, z]] = a1 * phase.sin() + a2 * (2.0 * phase).sin();
        }
    }

    let result = capture
        .detect_shock(&pressure, 1e-3, dz, c0, B_OVER_A_SOFT_TISSUE, f0)
        .expect("detect_shock");
    assert!(
        !result.harmonic_ratios.is_empty(),
        "harmonic analysis must run for SI inputs"
    );
    assert!((result.harmonic_ratios[0] - a2 / a1).abs() < 1e-9);
    assert!((result.thd - a2 / a1).abs() < 1e-9);
}

/// #1427 regression: `grad_z` is (nx, nz − 2) row-major, so the flat index
/// of the strongest front on row x = 3 must map back to z = idx % (nz − 2) + 1.
#[test]
fn shock_location_maps_flat_gradient_index_to_pressure_plane() {
    let capture = ShockCapture::new(ShockCapturingConfig {
        gradient_threshold: 1.0,
        ..Default::default()
    });
    let (nx, nz) = (9, 100);
    let mut pressure = leto::Array2::zeros((nx, nz));
    for x in 0..nx {
        // Row 3 carries the strongest front; every row steps at z = 50.
        let amplitude = if x == 3 { 1000.0 } else { 10.0 };
        for z in 0..nz {
            pressure[[x, z]] = if z < 50 { amplitude } else { -amplitude };
        }
    }

    let result = capture
        .detect_shock(
            &pressure,
            1e-3,
            1e-3,
            SOUND_SPEED_TISSUE,
            B_OVER_A_SOFT_TISSUE,
            MHZ_TO_HZ,
        )
        .expect("detect_shock");
    // The first maximal central difference is centred on plane 49.
    assert_eq!(result.shock_location, Some(49));
    assert_eq!(result.shock_strength, Some(2000.0));
    assert!((result.shock_distance.expect("distance") - 49.0e-3).abs() < 1e-15);
}

/// #1842: the steepness parameter τ = 1/(β c₀ p_max |∇p|_max) uses the
/// medium's β = 1 + B/(2A) (Hamilton & Blackstock 1998, §2.3.2), not water's
/// fixed 3.5. With B/A = 10 (β = 6) the old water β gave 6/3.5 ≈ 1.71× τ.
#[test]
fn steepness_uses_the_medium_nonlinearity() {
    let capture = ShockCapture::new(ShockCapturingConfig::default());
    let (nx, nz, dz) = (5, 32, 1e-3);
    let mut pressure = leto::Array2::zeros((nx, nz));
    for x in 0..nx {
        for z in 0..nz {
            pressure[[x, z]] = 2.0e3 * z as f64 * dz;
        }
    }
    let c0 = 1480.0;
    let result = capture
        .detect_shock(&pressure, 1e-3, dz, c0, 10.0, MHZ_TO_HZ)
        .expect("detect_shock");
    let (p_max, grad_max) = (2.0e3 * (nz - 1) as f64 * dz, 2.0e3);
    let expected = 1.0 / (6.0 * c0 * p_max * grad_max);
    assert!((result.max_gradient - grad_max).abs() < 1e-9);
    assert!(
        (result.steepness_parameter - expected).abs() <= 1e-12 * expected,
        "τ = {} vs {expected}",
        result.steepness_parameter
    );
}
