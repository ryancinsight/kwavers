//! CDF (Cohen-Daubechies-Feauveau) biorthogonal wavelet transform and filter bank.
//!
//! CDF wavelets are symmetric and biorthogonal, commonly used in image
//! compression (e.g., JPEG2000 uses CDF 5/3 lossless and CDF 9/7 lossy).
//!
//! Uses exact lifting factorizations (Daubechies & Sweldens 1998) for
//! machine-precision invertibility on all lengths `n >= 2` (trailing sample
//! passed through on odd lengths to match Haar and Daubechies).
//!
//! References:
//! - Cohen, Daubechies & Feauveau (1992): "Biorthogonal bases of compactly supported wavelets"
//! - Daubechies & Sweldens (1998): "Factoring wavelet transforms into lifting steps"

use kwavers_core::error::KwaversResult;
use leto::Array3;

use super::core::WaveletTransform;

// CDF 9/7 lifting constants (JPEG2000 Part 1, Daubechies & Sweldens 1998).
const CDF97_ALPHA: f64 = -1.586134342059924;
const CDF97_BETA: f64 = -0.052980118572961;
const CDF97_GAMMA: f64 = 0.882911075530934;
const CDF97_DELTA: f64 = 0.443506852043971;
const CDF97_K: f64 = 1.230174104914001;

impl WaveletTransform {
    /// CDF biorthogonal wavelet forward transform (multi-level separable 3D).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn cdf_forward(
        data: &mut Array3<f64>,
        p: usize,
        q: usize,
        levels: usize,
    ) -> KwaversResult<()> {
        Self::apply_separable_3d_forward(data, levels, |line| {
            if p == 9 && q == 7 {
                Self::cdf97_forward_1d(line);
            } else {
                // Exact Le Gall 5/3 lifting for CDF(5, 3) and invertible fallback
                Self::cdf53_forward_1d(line);
            }
        });
        Ok(())
    }

    /// CDF wavelet inverse transform (multi-level separable 3D).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn cdf_inverse(
        coeffs: &mut Array3<f64>,
        p: usize,
        q: usize,
        levels: usize,
    ) -> KwaversResult<()> {
        Self::apply_separable_3d_inverse(coeffs, levels, |line| {
            if p == 9 && q == 7 {
                Self::cdf97_inverse_1d(line);
            } else {
                Self::cdf53_inverse_1d(line);
            }
        });
        Ok(())
    }

    /// Forward Le Gall 5/3 lifting on the leading even prefix of `signal`.
    /// Trailing sample (for odd lengths) is passed through untouched.
    fn cdf53_forward_1d(signal: &mut [f64]) {
        let half = signal.len() / 2;
        if half == 0 {
            return;
        }
        let mut even: Vec<f64> = (0..half).map(|i| signal[2 * i]).collect();
        let mut odd: Vec<f64> = (0..half).map(|i| signal[2 * i + 1]).collect();

        // Predict: d[i] = odd[i] - 0.5 * (even[i] + even[i+1]) with symmetric reflection
        for i in 0..half {
            let next = even[(i + 1).min(half - 1)];
            odd[i] -= 0.5 * (even[i] + next);
        }
        // Update: s[i] = even[i] + 0.25 * (d[i-1] + d[i]) with symmetric reflection
        for i in 0..half {
            let prev = odd[i.saturating_sub(1)];
            even[i] += 0.25 * (prev + odd[i]);
        }

        signal[0..half].copy_from_slice(&even);
        signal[half..2 * half].copy_from_slice(&odd);
    }

    /// Inverse Le Gall 5/3 lifting on the leading even prefix of `coeffs`.
    fn cdf53_inverse_1d(coeffs: &mut [f64]) {
        let half = coeffs.len() / 2;
        if half == 0 {
            return;
        }
        let mut even: Vec<f64> = coeffs[0..half].to_vec();
        let mut odd: Vec<f64> = coeffs[half..2 * half].to_vec();

        // Undo update
        for i in 0..half {
            let prev = odd[i.saturating_sub(1)];
            even[i] -= 0.25 * (prev + odd[i]);
        }
        // Undo predict
        for i in 0..half {
            let next = even[(i + 1).min(half - 1)];
            odd[i] += 0.5 * (even[i] + next);
        }

        for i in 0..half {
            coeffs[2 * i] = even[i];
            coeffs[2 * i + 1] = odd[i];
        }
    }

    /// Forward CDF 9/7 lifting on the leading even prefix of `signal`.
    /// Trailing sample (for odd lengths) is passed through untouched.
    fn cdf97_forward_1d(signal: &mut [f64]) {
        let half = signal.len() / 2;
        if half == 0 {
            return;
        }
        let mut even: Vec<f64> = (0..half).map(|i| signal[2 * i]).collect();
        let mut odd: Vec<f64> = (0..half).map(|i| signal[2 * i + 1]).collect();

        for i in 0..half {
            let next = even[(i + 1).min(half - 1)];
            odd[i] += CDF97_ALPHA * (even[i] + next);
        }
        for i in 0..half {
            let prev = odd[i.saturating_sub(1)];
            even[i] += CDF97_BETA * (prev + odd[i]);
        }
        for i in 0..half {
            let next = even[(i + 1).min(half - 1)];
            odd[i] += CDF97_GAMMA * (even[i] + next);
        }
        for i in 0..half {
            let prev = odd[i.saturating_sub(1)];
            even[i] += CDF97_DELTA * (prev + odd[i]);
        }
        let inv_k = CDF97_K.recip();
        for i in 0..half {
            even[i] *= CDF97_K;
            odd[i] *= inv_k;
        }

        signal[0..half].copy_from_slice(&even);
        signal[half..2 * half].copy_from_slice(&odd);
    }

    /// Inverse CDF 9/7 lifting on the leading even prefix of `coeffs`.
    fn cdf97_inverse_1d(coeffs: &mut [f64]) {
        let half = coeffs.len() / 2;
        if half == 0 {
            return;
        }
        let mut even: Vec<f64> = coeffs[0..half].to_vec();
        let mut odd: Vec<f64> = coeffs[half..2 * half].to_vec();

        let inv_k = CDF97_K.recip();
        for i in 0..half {
            even[i] *= inv_k;
            odd[i] *= CDF97_K;
        }
        for i in 0..half {
            let prev = odd[i.saturating_sub(1)];
            even[i] -= CDF97_DELTA * (prev + odd[i]);
        }
        for i in 0..half {
            let next = even[(i + 1).min(half - 1)];
            odd[i] -= CDF97_GAMMA * (even[i] + next);
        }
        for i in 0..half {
            let prev = odd[i.saturating_sub(1)];
            even[i] -= CDF97_BETA * (prev + odd[i]);
        }
        for i in 0..half {
            let next = even[(i + 1).min(half - 1)];
            odd[i] -= CDF97_ALPHA * (even[i] + next);
        }

        for i in 0..half {
            coeffs[2 * i] = even[i];
            coeffs[2 * i + 1] = odd[i];
        }
    }

    /// Apply 1D orthogonal wavelet transform using circular filter bank.
    ///
    /// Transforms the leading even prefix `0..2*(n/2)` and leaves any trailing
    /// sample untouched for odd lengths (matching Haar).
    pub(super) fn apply_wavelet_1d(signal: &mut [f64], h: &[f64], g: &[f64]) {
        let n = signal.len();
        if n < 2 {
            return;
        }

        let half = n / 2;
        let m = 2 * half;
        let mut approx = vec![0.0; half];
        let mut detail = vec![0.0; half];

        for i in 0..half {
            let mut sum_h = 0.0;
            let mut sum_g = 0.0;

            for (k, &h_k) in h.iter().enumerate() {
                sum_h += h_k * signal[(2 * i + k) % m];
            }

            for (k, &g_k) in g.iter().enumerate() {
                sum_g += g_k * signal[(2 * i + k) % m];
            }

            approx[i] = sum_h;
            detail[i] = sum_g;
        }

        signal[0..half].copy_from_slice(&approx);
        signal[half..m].copy_from_slice(&detail);
    }

    /// Apply 1D inverse orthogonal wavelet transform (exact transpose of
    /// [`Self::apply_wavelet_1d`]).
    ///
    /// Transforms the leading even prefix `0..2*(n/2)` and leaves any trailing
    /// sample untouched for odd lengths (matching Haar).
    pub(super) fn apply_inverse_wavelet_1d(coeffs: &mut [f64], h: &[f64], g: &[f64]) {
        let n = coeffs.len();
        if n < 2 {
            return;
        }

        let half = n / 2;
        let m = 2 * half;
        let mut reconstructed = vec![0.0; m];

        for i in 0..half {
            let a = coeffs[i];
            let d = coeffs[half + i];

            for (k, &h_k) in h.iter().enumerate() {
                reconstructed[(2 * i + k) % m] += h_k * a;
            }

            for (k, &g_k) in g.iter().enumerate() {
                reconstructed[(2 * i + k) % m] += g_k * d;
            }
        }

        coeffs[0..m].copy_from_slice(&reconstructed);
    }
}
