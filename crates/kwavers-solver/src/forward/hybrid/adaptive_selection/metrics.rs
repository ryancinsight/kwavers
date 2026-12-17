// adaptive_selection/metrics.rs - Metrics for method selection

use crate::forward::nonlinear::kzk::spectral_helpers::wavenumber_vec;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_grid::Grid;
use leto::Array3 as LetoArray3;
use leto::ArrayView3;

/// Spectral analysis metrics for method selection
///
/// Every field is dimensionless and lies in `[0, 1]`, so the selector can
/// combine them with its weights.
#[derive(Debug, Clone)]
pub struct SpectralMetrics {
    /// Local roughness `min(1, |δp| / p_ref)` (0 = smooth, 1 = resolution
    /// limit or discontinuity); see [`SpectralMetrics::compute`].
    pub smoothness: f64,
    pub frequency_content: f64,
    pub spectral_centroid: f64,
    pub dispersion_error: f64,
}

impl SpectralMetrics {
    /// Compute spectral metrics from field data.
    ///
    /// `reference_amplitude` is the peak `|p|` of the whole field. Roughness
    /// is the central half-difference `δp = ½(p[i+1] − p[i−1], …)` at the
    /// region centre divided by it. For a resolved plane wave
    /// `p = A sin(kx)` this is `sin(kh)|cos(kx)| ≤ sin(kh)`, a direct measure
    /// of the phase advance per cell `kh = 2π/PPW` (Fornberg 1996, *A
    /// Practical Guide to Pseudospectral Methods*, Sec. 1.2), independent of
    /// the pressure units and amplitude (#1424). A quiet field
    /// (`reference_amplitude == 0`) is smooth.
    #[must_use]
    pub fn compute(field: ArrayView3<f64>, grid: &Grid, reference_amplitude: f64) -> Self {
        let smoothness = Self::compute_smoothness(field, reference_amplitude);
        let (frequency_content, spectral_centroid) = Self::compute_spectral_features(field, grid);
        let dispersion_error = Self::estimate_dispersion_error(field, grid);

        Self {
            smoothness,
            frequency_content,
            spectral_centroid,
            dispersion_error,
        }
    }

    fn compute_smoothness(field: ArrayView3<f64>, reference_amplitude: f64) -> f64 {
        let [nx, ny, nz] = field.shape();
        if nx < 3 || ny < 3 || nz < 3 || reference_amplitude.is_nan() || reference_amplitude <= 0.0
        {
            return 0.0;
        }
        let (i, j, k) = (nx / 2, ny / 2, nz / 2);
        let hx = 0.5 * (field[[i + 1, j, k]] - field[[i - 1, j, k]]);
        let hy = 0.5 * (field[[i, j + 1, k]] - field[[i, j - 1, k]]);
        let hz = 0.5 * (field[[i, j, k + 1]] - field[[i, j, k - 1]]);
        let roughness = hz.mul_add(hz, hx.mul_add(hx, hy * hy)).sqrt() / reference_amplitude;
        if roughness.is_finite() {
            roughness.min(1.0)
        } else {
            1.0
        }
    }

    fn compute_spectral_features(field: ArrayView3<f64>, grid: &Grid) -> (f64, f64) {
        use kwavers_math::fft::{Fft3d, Fft3dInOutExt, Shape3D};
        use std::f64::consts::PI;

        let [nx, ny, nz] = field.shape();

        // 1. Perform FFT
        // Create a new processor (acceptable cost for adaptive selection)
        let fft =
            Fft3d::new(Shape3D::new(nx, ny, nz).expect("invariant: field dimensions are non-zero"));

        let field_owned = LetoArray3::from_shape_vec([nx, ny, nz], field.iter().copied().collect())
            .expect("adaptive-selection field shape must match its Leto FFT shape");
        let spectrum = fft.forward(&field_owned);

        // 2. Compute Spectral Metrics
        let mut total_energy = 0.0;
        let mut weighted_k_sum = 0.0;
        let mut high_freq_energy = 0.0;

        // Nyquist limits and normalization factors
        let kx_max = PI / grid.dx;
        let ky_max = PI / grid.dy;
        let kz_max = PI / grid.dz;
        let k_max_norm = kz_max
            .mul_add(kz_max, ky_max.mul_add(ky_max, kx_max.powi(2)))
            .sqrt();
        let k_high_cutoff = k_max_norm * 0.5;
        let kx_vec = wavenumber_vec(nx, grid.dx);
        let ky_vec = wavenumber_vec(ny, grid.dy);
        let kz_vec = wavenumber_vec(nz, grid.dz);

        for k_idx in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let kz = kz_vec[k_idx];
                    let ky = ky_vec[j];
                    let kx = kx_vec[i];
                    let k_mag = kz.mul_add(kz, ky.mul_add(ky, kx.powi(2))).sqrt();

                    // Use squared magnitude (energy)
                    let energy = spectrum[[i, j, k_idx]].norm_sqr();

                    // Exclude DC component
                    if k_mag > 1e-10 {
                        total_energy += energy;
                        weighted_k_sum += k_mag * energy;

                        if k_mag > k_high_cutoff {
                            high_freq_energy += energy;
                        }
                    }
                }
            }
        }

        if total_energy > 0.0 {
            let spectral_centroid = (weighted_k_sum / total_energy) / k_max_norm;
            let frequency_content = high_freq_energy / total_energy;
            (frequency_content, spectral_centroid)
        } else {
            (0.0, 0.0)
        }
    }

    fn estimate_dispersion_error(_field: ArrayView3<f64>, grid: &Grid) -> f64 {
        // Estimate numerical dispersion based on grid resolution
        let min_wavelength = 2.0 * grid.dx.min(grid.dy).min(grid.dz);
        let ppw = min_wavelength / grid.dx; // Points per wavelength

        // Dispersion error increases as ppw decreases
        if ppw > 10.0 {
            0.01 // Very low dispersion
        } else if ppw > 4.0 {
            0.1 // Moderate dispersion
        } else {
            1.0 // High dispersion
        }
    }
}

/// Material property metrics
#[derive(Debug, Clone)]
pub struct MaterialMetrics {
    pub homogeneity: f64,
    pub interface_proximity: f64,
    pub impedance_contrast: f64,
}

impl MaterialMetrics {
    /// Compute material metrics
    #[must_use]
    pub fn compute(
        density: ArrayView3<f64>,
        sound_speed: ArrayView3<f64>,
        position: (usize, usize, usize),
    ) -> Self {
        let homogeneity = Self::compute_homogeneity(density, sound_speed);
        let interface_proximity = Self::compute_interface_proximity(density, position);
        let impedance_contrast = Self::compute_impedance_contrast(density, sound_speed);

        Self {
            homogeneity,
            interface_proximity,
            impedance_contrast,
        }
    }

    fn compute_homogeneity(density: ArrayView3<f64>, sound_speed: ArrayView3<f64>) -> f64 {
        // 1 − mean coefficient of variation of ρ and c, clamped to [0, 1].
        let density_cv = coefficient_of_variation(density.iter().copied());
        let speed_cv = coefficient_of_variation(sound_speed.iter().copied());

        (1.0 - (density_cv + speed_cv) / 2.0).clamp(0.0, 1.0)
    }

    fn compute_interface_proximity(
        density: ArrayView3<f64>,
        position: (usize, usize, usize),
    ) -> f64 {
        // Check for material discontinuities near position
        let (i, j, k) = position;
        let [nx, ny, nz] = density.shape();

        // Check neighbors for large changes
        let mut max_change = 0.0;
        let center = density[[i, j, k]];

        for di in -1i32..=1 {
            for dj in -1i32..=1 {
                for dk in -1i32..=1 {
                    if di == 0 && dj == 0 && dk == 0 {
                        continue;
                    }

                    let ni = (i as i32 + di) as usize;
                    let nj = (j as i32 + dj) as usize;
                    let nk = (k as i32 + dk) as usize;

                    if ni < nx && nj < ny && nk < nz {
                        max_change =
                            f64::max(max_change, relative_contrast(density[[ni, nj, nk]], center));
                    }
                }
            }
        }

        max_change
    }

    fn compute_impedance_contrast(density: ArrayView3<f64>, sound_speed: ArrayView3<f64>) -> f64 {
        // Compute acoustic impedance variation: coefficient of variation of ρ·c.
        coefficient_of_variation(
            density
                .iter()
                .zip(sound_speed.iter())
                .map(|(&rho, &c)| rho * c),
        )
    }
}

/// Symmetric relative contrast `|a − b| / max(|a|, |b|)` in `[0, 1]`; zero
/// when both values vanish. Shared by the adaptive selector and the domain
/// decomposition so both measure a material jump the same way.
pub(in crate::forward::hybrid) fn relative_contrast(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs());
    if scale > 0.0 {
        (a - b).abs() / scale
    } else {
        0.0
    }
}

/// Population coefficient of variation (standard deviation with `ddof = 0`
/// divided by `|mean|`).
///
/// The mean is `Σx / n` and the population variance is `Σ(x − mean)² / n`.
/// An empty or constant-zero input yields `0.0`; a zero mean with non-zero
/// spread yields `+∞` (maximally inhomogeneous), never NaN.
fn coefficient_of_variation(values: impl IntoIterator<Item = f64>) -> f64 {
    let samples: Vec<f64> = values.into_iter().collect();
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    let mean = samples.iter().sum::<f64>() / n as f64;
    let variance = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    let std = variance.sqrt();
    if std == 0.0 {
        0.0
    } else if mean == 0.0 {
        f64::INFINITY
    } else {
        std / mean.abs()
    }
}

/// Computational efficiency metrics
#[derive(Debug, Clone)]
pub struct ComputationalMetrics {
    pub grid_resolution_quality: f64,
    pub stability_margin: f64,
    pub memory_efficiency: f64,
}

impl ComputationalMetrics {
    /// Compute efficiency metrics
    pub fn compute(grid: &Grid, dt: f64, sound_speed: f64) -> Self {
        let grid_resolution_quality = Self::compute_resolution_quality(grid, sound_speed);
        let stability_margin = Self::compute_stability_margin(grid, dt, sound_speed);
        let memory_efficiency = Self::estimate_memory_efficiency(grid);

        Self {
            grid_resolution_quality,
            stability_margin,
            memory_efficiency,
        }
    }

    fn compute_resolution_quality(grid: &Grid, sound_speed: f64) -> f64 {
        // Points per wavelength at typical frequency
        const TYPICAL_FREQUENCY: f64 = MHZ_TO_HZ; // 1 MHz
        let wavelength = sound_speed / TYPICAL_FREQUENCY;
        let ppw = wavelength / grid.dx.min(grid.dy).min(grid.dz);

        // Quality score based on ppw
        (ppw / 10.0).min(1.0)
    }

    fn compute_stability_margin(grid: &Grid, dt: f64, sound_speed: f64) -> f64 {
        // CFL headroom `Δt_max / Δt`, saturated at 1 (any stable step is
        // equally stable) so it is a [0, 1] score weight like the others.
        let max_dt = 0.5 * grid.dx.min(grid.dy).min(grid.dz) / sound_speed;
        let margin = max_dt / dt;
        if margin.is_nan() {
            0.0
        } else {
            margin.min(1.0)
        }
    }

    fn estimate_memory_efficiency(grid: &Grid) -> f64 {
        // Estimate based on grid size
        let total_points = grid.nx * grid.ny * grid.nz;

        if total_points < 1_000_000 {
            1.0 // Excellent
        } else if total_points < 10_000_000 {
            0.7 // Good
        } else {
            0.4 // May need optimization
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::test_info;
    use leto::Array3;
    use std::f64::consts::PI;

    #[test]
    fn test_spectral_metrics_computation() {
        let nx = 32;
        let ny = 32;
        let nz = 32;
        let dx = 0.001;
        let grid = Grid::new(nx, ny, nz, dx, dx, dx).unwrap();

        let mut field_low = Array3::zeros((nx, ny, nz));
        let mut field_high = Array3::zeros((nx, ny, nz));

        // Low frequency: 1 period
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let x = i as f64 * dx;
                    field_low[[i, j, k]] = (2.0 * PI * x / (nx as f64 * dx)).sin();
                }
            }
        }

        // High frequency: 8 periods
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let x = i as f64 * dx;
                    field_high[[i, j, k]] = (2.0 * PI * x * 8.0 / (nx as f64 * dx)).sin();
                }
            }
        }

        let metrics_low = SpectralMetrics::compute(field_low.view(), &grid, 1.0);
        let metrics_high = SpectralMetrics::compute(field_high.view(), &grid, 1.0);

        test_info!("Low Freq Metrics: {:?}", metrics_low);
        test_info!("High Freq Metrics: {:?}", metrics_high);

        // High frequency content should be higher for the high frequency field
        assert!(
            metrics_high.frequency_content > metrics_low.frequency_content,
            "High frequency field should have higher frequency content score"
        );

        // Spectral centroid should be higher for high frequency field
        assert!(
            metrics_high.spectral_centroid > metrics_low.spectral_centroid,
            "High frequency field should have higher spectral centroid"
        );
    }
}
