//! Daubechies wavelet transform implementation.
//!
//! Implements Daubechies-N wavelet using filter coefficients.
//! The Daubechies family provides compact support and maximum
//! number of vanishing moments for given support length.
//!
//! References:
//! - Daubechies (1992): "Ten Lectures on Wavelets"
//! - Mallat (2008): "A Wavelet Tour of Signal Processing"

use kwavers_core::error::KwaversResult;
use leto::Array3;

use super::core::WaveletTransform;

impl WaveletTransform {
    /// Daubechies wavelet forward transform (multi-level separable 3D).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn daubechies_forward(
        data: &mut Array3<f64>,
        order: usize,
        levels: usize,
    ) -> KwaversResult<()> {
        let h = Self::daubechies_coefficients(order);
        let g = Self::wavelet_highpass_from_lowpass(&h);
        Self::apply_separable_3d_forward(data, levels, |line| {
            Self::apply_wavelet_1d(line, &h, &g);
        });
        Ok(())
    }

    /// Daubechies wavelet inverse transform (multi-level separable 3D).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn daubechies_inverse(
        coeffs: &mut Array3<f64>,
        order: usize,
        levels: usize,
    ) -> KwaversResult<()> {
        let h = Self::daubechies_coefficients(order);
        let g = Self::wavelet_highpass_from_lowpass(&h);
        Self::apply_separable_3d_inverse(coeffs, levels, |line| {
            Self::apply_inverse_wavelet_1d(line, &h, &g);
        });
        Ok(())
    }

    /// Get Daubechies-N filter coefficients.
    /// Returns normalized lowpass filter coefficients.
    pub(super) fn daubechies_coefficients(order: usize) -> Vec<f64> {
        use std::f64::consts::FRAC_1_SQRT_2;

        match order {
            // Orthonormal Daubechies-4 (4-tap, 2 vanishing moments): Σh = √2, Σh² = 1.
            2 | 4 => vec![
                0.4829629131445341,
                0.8365163037378079,
                0.2241438680420134,
                -0.1294095225512603,
            ],
            _ => {
                // Default to Haar for unsupported orders
                vec![FRAC_1_SQRT_2, FRAC_1_SQRT_2]
            }
        }
    }

    /// Generate highpass filter from lowpass using quadrature mirror relationship.
    pub(super) fn wavelet_highpass_from_lowpass(h: &[f64]) -> Vec<f64> {
        let n = h.len();
        let mut g = vec![0.0; n];
        for i in 0..n {
            g[i] = if i % 2 == 0 {
                h[n - 1 - i]
            } else {
                -h[n - 1 - i]
            };
        }
        g
    }
}
