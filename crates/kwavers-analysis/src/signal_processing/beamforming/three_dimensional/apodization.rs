//! Apodization Window Functions for 3D Beamforming
//!
//! This module implements apodization (spatial windowing) functions for sidelobe
//! reduction and improved image quality in 3D volumetric beamforming. Apodization
//! weights are applied to transducer elements to taper the aperture function.
//!
//! # Theory
//!
//! Apodization reduces sidelobe levels in the point spread function (PSF) at the
//! cost of slightly increased mainlobe width. The trade-off is well-documented in
//! classical beamforming literature (Van Trees, 2002).
//!
//! # Supported Windows
//!
//! - **Rectangular**: No weighting (uniform illumination)
//! - **Hamming**: α = 0.54, β = 0.46, with a nonzero rim
//! - **Hann**: Raised cosine with a zero rim
//! - **Blackman**: Three-term cosine
//! - **Gaussian**: σ in radii. Zero selects only a sampled center, if present.
//! - **Custom**: User-provided weights for specialized applications
//!
//! # References
//!
//! - Harris (1978): "On the use of windows for harmonic analysis with the discrete Fourier transform"
//! - Van Trees (2002): "Optimum Array Processing"
//! - Thomenius (1996): "Evolution of ultrasound beamformers"

use super::config::Beamforming3dApodizationWindow;
use kwavers_math::ApodizationType;
use leto::Array3;

/// Create 3D apodization weights for a transducer array
///
/// # Arguments
///
/// * `num_elements` - Number of elements in each dimension (nx, ny, nz)
/// * `window` - Apodization window type
///
/// # Returns
///
/// Built-in weights in [0, 1] for finite inputs. Custom values are cast as supplied.
///
/// # Mathematical Formulation
///
/// For each element at position (i, j, k), compute normalized coordinates:
/// ```text
/// x = 2i/(nx-1) - 1  ∈ [-1, 1]
/// y = 2j/(ny-1) - 1  ∈ [-1, 1]
/// z = 2k/(nz-1) - 1  ∈ [-1, 1]
/// r = min(1, √(x² + y² + z²))  (corners receive the rim value)
/// ```
///
/// Then apply the window function w(r) based on the selected window type.
///
/// Shared by CPU and GPU delay-and-sum paths. A singleton axis lies at the center.
#[must_use]
pub fn create_apodization_weights(
    num_elements: (usize, usize, usize),
    window: &Beamforming3dApodizationWindow,
) -> Array3<f32> {
    use Beamforming3dApodizationWindow as Window;

    match window {
        Window::Rectangular => Array3::ones(num_elements),
        Window::Custom(values) => {
            // Row-major prefix, unit padding, ignore any surplus. Never mirror a custom mask.
            let mut weights = Array3::ones(num_elements);
            for (dst, &src) in weights.iter_mut().zip(values) {
                *dst = src as f32;
            }
            weights
        }
        Window::Hamming => {
            radial_volume(num_elements, |r| ApodizationType::Hamming.radial_weight(r))
        }
        Window::Hann => radial_volume(num_elements, |r| ApodizationType::Hanning.radial_weight(r)),
        Window::Blackman => radial_volume(num_elements, |r| {
            ApodizationType::Blackman.radial_weight(r).clamp(0.0, 1.0)
        }),
        Window::Gaussian { sigma } => {
            let kind = ApodizationType::Gaussian { sigma: *sigma };
            radial_volume(num_elements, |r| kind.radial_weight(r))
        }
    }
}

// Dispatch once per volume. Evaluate one octant in f64 and round only
// the output. Mirror complete rows and planes in the final allocation.
fn radial_volume(shape: (usize, usize, usize), weight: impl Fn(f64) -> f64) -> Array3<f32> {
    let (nx, ny, nz) = shape;
    let mut weights = Array3::zeros(shape);
    if nx == 0 || ny == 0 || nz == 0 {
        return weights;
    }
    let data = weights.iter_mut().into_slice();
    // Degenerate line arrays need no plane copies or Euclidean norm.
    let n = data.len();
    if n == nx.max(ny).max(nz) {
        let span = n - 1;
        for i in 0..n.div_ceil(2) {
            let r = (span - 2 * i) as f64 / span.max(1) as f64;
            data[i] = weight(r) as f32;
            data[span - i] = data[i];
        }
        return weights;
    }
    let plane = ny * nz;
    let edge = weight(1.0) as f32;
    for i in 0..nx.div_ceil(2) {
        let start = i * plane;
        for j in 0..ny.div_ceil(2) {
            let offset = start + j * nz;
            let row = &mut data[offset..offset + nz];
            for k in 0..nz.div_ceil(2) {
                let r = compute_normalized_radius(i, j, k, nx, ny, nz);
                row[k] = if r >= 1.0 { edge } else { weight(r) as f32 };
            }
            for k in 0..nz / 2 {
                row[nz - 1 - k] = row[k];
            }
        }
        for j in 0..ny / 2 {
            let offset = start + j * nz;
            data.copy_within(offset..offset + nz, start + (ny - 1 - j) * nz);
        }
    }
    for i in 0..nx / 2 {
        data.copy_within(i * plane..(i + 1) * plane, (nx - 1 - i) * plane);
    }
    weights
}

#[inline]
fn compute_normalized_radius(i: usize, j: usize, k: usize, nx: usize, ny: usize, nz: usize) -> f64 {
    let axis = |i: usize, n: usize| {
        if n > 1 {
            2.0 * i as f64 / (n - 1) as f64 - 1.0
        } else {
            0.0
        }
    };
    let (x, y, z) = (axis(i, nx), axis(j, ny), axis(k, nz));
    (x * x + y * y + z * z).sqrt().min(1.0)
}

#[cfg(test)]
mod qualification;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rectangular_window() {
        let weights =
            create_apodization_weights((8, 8, 4), &Beamforming3dApodizationWindow::Rectangular);
        assert_eq!(weights.shape(), [8, 8, 4]);
        // All weights should be 1.0 for rectangular window
        assert!(weights.iter().all(|&w| (w - 1.0).abs() < 1e-6));
    }

    #[test]
    fn test_hamming_window() {
        let weights =
            create_apodization_weights((16, 16, 8), &Beamforming3dApodizationWindow::Hamming);
        assert_eq!(weights.shape(), [16, 16, 8]);
        // All weights should be in valid range
        assert!(weights.iter().all(|&w| (0.0..=1.0).contains(&w)));
        // Check that weights vary across the array (not uniform)
        let corner_weight = weights[[0, 0, 0]];
        let mid_weight = weights[[8, 8, 4]];
        assert!(
            (mid_weight - corner_weight).abs() > 0.01,
            "Hamming weights should vary: corner={}, mid={}",
            corner_weight,
            mid_weight
        );
    }

    #[test]
    fn test_hann_window() {
        let weights =
            create_apodization_weights((12, 12, 6), &Beamforming3dApodizationWindow::Hann);
        assert_eq!(weights.shape(), [12, 12, 6]);
        assert!(weights.iter().all(|&w| (0.0..=1.0).contains(&w)));
        // Corner elements should have reduced weight (but for small arrays, may be close to 1.0)
        let corner_weight = weights[[0, 0, 0]];
        // For Hann window, corner weight depends on normalized radius
        assert!(
            (0.0..=1.0).contains(&corner_weight),
            "Corner weight: {}",
            corner_weight
        );
    }

    #[test]
    fn test_blackman_window() {
        let weights =
            create_apodization_weights((10, 10, 5), &Beamforming3dApodizationWindow::Blackman);
        assert_eq!(weights.shape(), [10, 10, 5]);
        assert!(weights.iter().all(|&w| (0.0..=1.0).contains(&w)));
    }

    #[test]
    fn test_gaussian_window() {
        let sigma = 0.5;
        let weights = create_apodization_weights(
            (8, 8, 4),
            &Beamforming3dApodizationWindow::Gaussian { sigma },
        );
        assert_eq!(weights.shape(), [8, 8, 4]);
        assert!(weights.iter().all(|&w| (0.0..=1.0).contains(&w)));
        // Center should have maximum weight (closest to array center)
        // For 8x8x4 array, center is at [3.5, 3.5, 1.5]
        let center_weight = weights[[4, 4, 2]];
        assert!(center_weight > 0.7, "Center weight: {}", center_weight);
    }

    #[test]
    fn test_custom_window() {
        let custom_weights = vec![0.5_f64; 8 * 8 * 4];
        let weights = create_apodization_weights(
            (8, 8, 4),
            &Beamforming3dApodizationWindow::Custom(custom_weights),
        );
        assert_eq!(weights.shape(), [8, 8, 4]);
        // All weights should be 0.5
        assert!(weights.iter().all(|&w| (w - 0.5).abs() < 1e-6));
    }

    #[test]
    fn test_normalized_radius_center() {
        let r = compute_normalized_radius(4, 4, 2, 9, 9, 5);
        assert!(r.abs() < 1e-5, "Center radius should be ~0, got {}", r);
    }

    #[test]
    fn test_normalized_radius_edge() {
        let r = compute_normalized_radius(8, 4, 2, 9, 9, 5);
        assert!(r > 0.5 && r <= 1.0, "Edge radius: {}", r);
    }
}
