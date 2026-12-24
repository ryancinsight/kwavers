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

/// Reconstruct photoacoustic image using time-reversal
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn reconstruct_pa_image(
    pressure_fields: &[Array3<f64>],
    _config: &ClinicalPhotoacousticConfig,
) -> KwaversResult<Array3<f64>> {
    // Simple back-projection reconstruction
    // In practice, this would use proper time-reversal algorithms
    let mut reconstructed = Array3::zeros(pressure_fields[0].shape());

    let [nx, ny, nz] = reconstructed.shape();
    for field in pressure_fields {
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    reconstructed[[x, y, z]] += field[[x, y, z]];
                }
            }
        }
    }

    // Normalize
    let max_val = reconstructed.iter().copied().fold(0.0f64, f64::max);
    if max_val > 0.0 {
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    reconstructed[[x, y, z]] /= max_val;
                }
            }
        }
    }

    Ok(reconstructed)
}

/// Compute photoacoustic SNR
#[must_use]
pub fn compute_pa_snr(image: &Array3<f64>) -> f64 {
    let voxel_count = image.size();
    if voxel_count == 0 {
        return 0.0;
    }
    let mean = image.iter().sum::<f64>() / voxel_count as f64;
    let variance = image.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / voxel_count as f64;
    let std = variance.sqrt();

    if std > 0.0 {
        20.0 * (mean / std).log10() // SNR in dB
    } else {
        0.0
    }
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
