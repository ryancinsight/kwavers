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
    // Default lateral/elevational spacing of 1 mm when caller does not supply geometry.
    generate_realistic_rf_volume_with_spacing(
        volume_dims,
        (0.001, 0.001),
        sound_speed,
        sampling_frequency,
        center_frequency,
    )
}

/// Generate a synthetic pulse-echo RF volume using explicit lateral and
/// elevational voxel spacings `[m]`.
///
/// Uses `z = depth * c / (2 * fs)` along the axial dimension, two-way delay
/// `2 * distance / c`, and frequency-dependent soft-tissue attenuation
/// `α ≈ 0.5 dB/(cm·MHz)`.
#[must_use]
pub fn generate_realistic_rf_volume_with_spacing(
    volume_dims: (usize, usize, usize),
    lateral_elev_spacing_m: (f64, f64),
    sound_speed: f64,
    sampling_frequency: f64,
    center_frequency: f64,
) -> Array3<f64> {
    let (num_depth, num_lat, num_elev) = volume_dims;
    let (lat_spacing, elev_spacing) = lateral_elev_spacing_m;
    let mut rf_data = Array3::zeros([num_depth, num_lat, num_elev]);

    let half_c_dt = 0.5 * sound_speed / sampling_frequency;
    let inv_fs = 1.0 / sampling_frequency;
    let omega = TWO_PI * center_frequency;
    let elev_center = num_elev as f64 * 0.5;
    let lat_center = num_lat as f64 * 0.5;
    let lat_spacing_sq = lat_spacing * lat_spacing;
    let elev_spacing_sq = elev_spacing * elev_spacing;
    // Soft-tissue attenuation: α₀ = 0.5 dB/(cm·MHz) converted to Np/m.
    let db_to_np = core::f64::consts::LN_10 / 20.0;
    let f0_mhz = center_frequency * 1e-6;
    let alpha_np_per_m = 0.5 * f0_mhz * 100.0 * db_to_np;

    for elev in 0..num_elev {
        let de_sq = (elev as f64 - elev_center).powi(2) * elev_spacing_sq;
        for lat in 0..num_lat {
            let lateral_sq = (lat as f64 - lat_center)
                .powi(2)
                .mul_add(lat_spacing_sq, de_sq);
            for depth in 0..num_depth {
                // Pulse-echo depth z = c * t / 2, squared for 3D Euclidean path length
                let z = depth as f64 * half_c_dt;
                let distance = z.mul_add(z, lateral_sq).sqrt();

                let attenuation = (-alpha_np_per_m * distance).exp();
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
    generate_realistic_rf_volume_with_spacing(
        config.volume_dims,
        (config.voxel_spacing.1, config.voxel_spacing.2),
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
    config: &ClinicalPhotoacousticConfig,
    dims: [usize; 3],
) -> (Vec<Array3<f64>>, Vec<f64>) {
    generate_realistic_pa_data_with_spacing(config, dims, [0.001, 0.001, 0.001])
}

/// Generate realistic photoacoustic pressure fields `[Pa]` on the requested
/// acquisition grid using explicit voxel spacing `[m]`.
#[must_use]
pub fn generate_realistic_pa_data_with_spacing(
    _config: &ClinicalPhotoacousticConfig,
    dims: [usize; 3],
    voxel_spacing_m: [f64; 3],
) -> (Vec<Array3<f64>>, Vec<f64>) {
    // Generate time-resolved pressure fields
    let time_points = vec![0.0, 2e-6, 4e-6, 6e-6, 8e-6]; // 5 time points
    let mut pressure_fields = Vec::new();

    let [nx, ny, nz] = dims;
    let [dx, dy, dz] = voxel_spacing_m;
    let (cx, cy, cz) = (nx as f64 / 2.0, ny as f64 / 2.0, nz as f64 / 2.0);
    // Peak pressure p₀ = 100 kPa at source radius r₀ = 1 cm; spreading ratio
    // r₀ / (r + r₀) is dimensionless so amplitude stays in Pa.
    const P0_PA: f64 = 1e5;
    const R0_M: f64 = 0.01;
    for &t in &time_points {
        let mut field = Array3::from_elem(dims, 0.0);

        // Generate realistic PA wave propagation
        for z in 0..nz {
            let dz_m = (z as f64 - cz) * dz;
            for y in 0..ny {
                let dy_m = (y as f64 - cy) * dy;
                for x in 0..nx {
                    let dx_m = (x as f64 - cx) * dx;
                    let r = dz_m
                        .mul_add(dz_m, dy_m.mul_add(dy_m, dx_m * dx_m))
                        .sqrt();
                    let propagation_time = r / SOUND_SPEED_TISSUE; // speed of sound

                    if t >= propagation_time {
                        // Gaussian pulse with dimensionless spherical spreading
                        let amplitude = P0_PA
                            * (R0_M / (r + R0_M))
                            * (-((t - propagation_time) * 5e6).powi(2)).exp();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pa_data_peak_pressure_respects_p0_units() {
        let cfg = ClinicalPhotoacousticConfig {
            _wavelength: 750e-9,
            _optical_energy: 1e-3,
            _absorption_coefficient: 100.0,
            _speed_of_sound: 1540.0,
            _sampling_frequency: 40e6,
            _num_detectors: 64,
            _detector_radius: 0.02,
            _center_frequency: 5e6,
        };
        let (fields, _) = generate_realistic_pa_data_with_spacing(&cfg, [8, 8, 8], [0.001; 3]);
        let max_pa = fields
            .iter()
            .flat_map(|f| f.iter().copied())
            .fold(0.0_f64, f64::max);
        assert!(max_pa > 0.0, "expected non-zero PA pressure");
        assert!(
            max_pa <= 1e5,
            "peak PA pressure must not exceed p0 = 100 kPa, got {max_pa} Pa"
        );
    }

    #[test]
    fn rf_volume_attenuation_depends_on_frequency() {
        let low = generate_realistic_rf_volume_with_spacing(
            (64, 1, 1),
            (0.001, 0.001),
            1540.0,
            40e6,
            2e6,
        );
        let high = generate_realistic_rf_volume_with_spacing(
            (64, 1, 1),
            (0.001, 0.001),
            1540.0,
            40e6,
            10e6,
        );
        let max_abs = |arr: &Array3<f64>| {
            arr.iter()
                .skip(20)
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
        };
        assert!(max_abs(&high) < max_abs(&low));
    }
}
