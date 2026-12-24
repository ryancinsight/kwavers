use super::config::{ClinicalPhotoacousticConfig, ElastographyConfig};
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_TISSUE};
use kwavers_core::error::KwaversResult;
use leto::Array3;

#[cfg(feature = "gpu")]
use kwavers_analysis::signal_processing::beamforming::three_dimensional::config::BeamformingConfig3D;
use kwavers_core::constants::numerical::TWO_PI;

#[must_use]
pub fn generate_realistic_rf_volume(
    volume_dims: (usize, usize, usize),
    sound_speed: f64,
    sampling_frequency: f64,
    center_frequency: f64,
) -> Array3<f64> {
    let (num_depth, num_lat, num_elev) = volume_dims;
    let mut rf_data = Array3::zeros([num_depth, num_lat, num_elev]);

    let half_c_dt = 0.5 * sound_speed / sampling_frequency;
    let inv_fs = 1.0 / sampling_frequency;
    let omega = TWO_PI * center_frequency;
    let elev_center = num_elev as f64 * 0.5;
    let lat_center = num_lat as f64 * 0.5;

    for elev in 0..num_elev {
        let de_sq = (elev as f64 - elev_center).powi(2) * 0.0001;
        for lat in 0..num_lat {
            let lateral_sq = (lat as f64 - lat_center).powi(2).mul_add(0.0001, de_sq);
            for depth in 0..num_depth {
                // Pulse-echo depth z = c * t / 2, squared for 3D Euclidean path length
                let z = depth as f64 * half_c_dt;
                let distance = z.mul_add(z, lateral_sq).sqrt();

                let attenuation = (-0.5 * distance * 100.0).exp();
                let scattering = (rand::random::<f64>() - 0.5) * 0.1;

                let t = depth as f64 * inv_fs;
                let two_way_time = 2.0 * distance / sound_speed;
                let envelope = (-((t - two_way_time) * omega).powi(2) * 0.5).exp();
                let rf_signal = envelope * (omega * t).sin() * attenuation * (1.0 + scattering);

                rf_data[[depth, lat, elev]] = rf_signal;
            }
        }
    }

    rf_data
}

#[cfg(feature = "gpu")]
pub fn generate_realistic_rf_data(config: &BeamformingConfig3D) -> Array3<f64> {
    generate_realistic_rf_volume(
        config.volume_dims,
        config.sound_speed,
        config.sampling_frequency,
        config.center_frequency,
    )
}

/// Generate realistic photoacoustic data on the requested acquisition grid.
///
/// `dims` must match the ultrasound acquisition grid: the clinical workflow
/// fuses modalities through rigid mutual-information registration, which
/// requires equally shaped volumes.
#[must_use]
pub fn generate_realistic_pa_data(
    _config: &ClinicalPhotoacousticConfig,
    dims: [usize; 3],
) -> (Vec<Array3<f64>>, Vec<f64>) {
    // Generate time-resolved pressure fields
    let time_points = vec![0.0, 2e-6, 4e-6, 6e-6, 8e-6]; // 5 time points
    let mut pressure_fields = Vec::new();

    let [nx, ny, nz] = dims;
    let (cx, cy, cz) = (nx as f64 / 2.0, ny as f64 / 2.0, nz as f64 / 2.0);
    for &t in &time_points {
        let mut field = Array3::from_elem(dims, 0.0);

        // Generate realistic PA wave propagation
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let r = (z as f64 - cz)
                        .mul_add(
                            z as f64 - cz,
                            (y as f64 - cy).mul_add(y as f64 - cy, (x as f64 - cx).powi(2)),
                        )
                        .sqrt()
                        * 0.001; // distance in meters
                    let propagation_time = r / SOUND_SPEED_TISSUE; // speed of sound

                    if t >= propagation_time {
                        // Gaussian pulse with spherical spreading
                        let amplitude =
                            1e5 * (-((t - propagation_time) * 5e6).powi(2)).exp() / (r + 0.01); // 100 kPa peak
                        let variation = (rand::random::<f64>()).max(0.1);
                        field[[x, y, z]] = amplitude * variation; // Add some variation
                    }
                }
            }
        }

        pressure_fields.push(field);
    }

    (pressure_fields, time_points)
}

/// Normalized voxelwise max |pressure| for synthetic fusion only.
/// Full-volume snapshots are not detector traces. This does no time reversal.
/// Reuse one snapshot and release the others before registration.
///
/// # Errors
/// Reject zero extents and nonfinite pressure. The series enforces a common grid.
pub fn synthetic_pa_peak_projection(
    series: crate::photoacoustic::PressureFieldSeries,
) -> KwaversResult<Array3<f64>> {
    use kwavers_core::error::KwaversError;
    let mut frames = series.into_inner();
    let mut peak = frames
        .pop()
        .ok_or_else(|| KwaversError::InvalidInput("missing PA snapshots".to_owned()))?;
    if peak.size() == 0 {
        return Err(KwaversError::InvalidInput("empty PA grid".to_owned()));
    }
    let mut scale = 0.0_f64;
    for x in peak.iter_mut() {
        if !x.is_finite() {
            return Err(KwaversError::InvalidInput(
                "nonfinite PA pressure".to_owned(),
            ));
        }
        *x = x.abs();
        scale = scale.max(*x);
    }
    for frame in frames {
        for (x, &v) in peak.iter_mut().zip(frame.iter()) {
            if !v.is_finite() {
                return Err(KwaversError::InvalidInput(
                    "nonfinite PA pressure".to_owned(),
                ));
            }
            *x = x.max(v.abs());
            scale = scale.max(*x);
        }
    }
    if scale > 0. {
        for x in peak.iter_mut() {
            *x /= scale;
        }
    }
    Ok(peak)
}

#[test]
fn synthetic_peak_handles_polarity_repetition_and_invalid_inputs() {
    use crate::photoacoustic::PressureFieldSeries;
    let mut a = Array3::from_elem([1, 1, 2], 2.);
    a[[0, 0, 0]] = -4.;
    let b = Array3::from_elem([1, 1, 2], 1.);
    assert!(PressureFieldSeries::new(vec![]).is_err());
    assert!(PressureFieldSeries::new(vec![a.clone(), Array3::zeros([1, 1, 1])]).is_err());
    for frames in [vec![a.clone(), b.clone()], vec![b.clone(), a, b]] {
        let p = synthetic_pa_peak_projection(PressureFieldSeries::new(frames).unwrap()).unwrap();
        assert_eq!(p[[0, 0, 0]], 1.);
        assert_eq!(p[[0, 0, 1]], 0.5);
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let s = PressureFieldSeries::new(vec![Array3::from_elem([1, 1, 1], bad)]).unwrap();
        assert!(synthetic_pa_peak_projection(s).is_err());
    }
    let z = PressureFieldSeries::new(vec![Array3::zeros([1, 1, 1])]).unwrap();
    assert_eq!(synthetic_pa_peak_projection(z).unwrap()[[0, 0, 0]], 0.);
}

/// Generate realistic elastography data on the requested acquisition grid.
///
/// `dims` must match the ultrasound acquisition grid: the clinical workflow
/// fuses modalities through rigid mutual-information registration, which
/// requires equally shaped volumes.
#[must_use]
pub fn generate_realistic_elastography_data(
    _config: &ElastographyConfig,
    dims: [usize; 3],
) -> (Array3<f64>, Array3<f64>, Array3<f64>) {
    let [nx, ny, nz] = dims;
    let (cx, cy) = (nx as f64 / 2.0, ny as f64 / 2.0);

    // Generate realistic tissue properties
    let mut youngs_modulus = Array3::zeros(dims);
    let mut shear_modulus = Array3::zeros(dims);
    let mut shear_wave_speed = Array3::zeros(dims);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                // Create layered tissue structure
                let depth = z as f64 * 0.001; // depth in meters

                // Base properties (incompressible soft tissue: ν ≈ 0.5 ⇒ G = E / 3)
                let mut e_mod = 10e3; // 10 kPa
                let mut g_mod = e_mod / 3.0;

                // Add inclusions (harder regions), centred on the grid
                if (y as f64 - cy).mul_add(y as f64 - cy, (x as f64 - cx).powi(2)) < 100.0
                    && depth > 0.02
                    && depth < 0.04
                {
                    e_mod = 50e3; // 50 kPa inclusion
                    g_mod = e_mod / 3.0;
                }

                // Add some spatial variation
                let variation = (rand::random::<f64>() - 0.5) * 0.2;
                e_mod *= (1.0f64 + variation).max(0.5f64);
                g_mod *= (1.0f64 + variation).max(0.5f64);

                youngs_modulus[[x, y, z]] = e_mod;
                shear_modulus[[x, y, z]] = g_mod;

                // Shear wave speed from modulus and density (ρ ≈ 1000 kg/m³)
                // ρ ≈ DENSITY_WATER_NOMINAL (1000 kg/m³) for soft tissue approximation
                shear_wave_speed[[x, y, z]] = (g_mod / DENSITY_WATER_NOMINAL).sqrt();
            }
        }
    }

    (youngs_modulus, shear_modulus, shear_wave_speed)
}
