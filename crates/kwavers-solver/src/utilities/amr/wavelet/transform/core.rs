//! WaveletTransform struct and public API.

use crate::workspace::inplace_ops::apply_inplace;
use kwavers_core::error::KwaversResult;
use leto::Array3;

use super::super::types::WaveletBasis;

/// Wavelet transform for AMR
#[derive(Debug)]
pub struct WaveletTransform {
    pub(super) basis: WaveletBasis,
    pub(super) levels: usize,
}

impl WaveletTransform {
    /// Create a new wavelet transform
    #[must_use]
    pub fn new(basis: WaveletBasis, levels: usize) -> Self {
        Self { basis, levels }
    }

    /// Forward wavelet transform
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn forward(&self, data: &Array3<f64>) -> KwaversResult<Array3<f64>> {
        let mut result = data.clone();

        match self.basis {
            WaveletBasis::Haar => self.haar_forward(&mut result)?,
            WaveletBasis::Daubechies(n) => Self::daubechies_forward(&mut result, n, self.levels)?,
            WaveletBasis::CDF(p, q) => Self::cdf_forward(&mut result, p, q, self.levels)?,
        }

        Ok(result)
    }

    /// Inverse wavelet transform
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn inverse(&self, coeffs: &Array3<f64>) -> KwaversResult<Array3<f64>> {
        let mut result = coeffs.clone();

        match self.basis {
            WaveletBasis::Haar => self.haar_inverse(&mut result)?,
            WaveletBasis::Daubechies(n) => Self::daubechies_inverse(&mut result, n, self.levels)?,
            WaveletBasis::CDF(p, q) => Self::cdf_inverse(&mut result, p, q, self.levels)?,
        }

        Ok(result)
    }

    /// Apply a 1D forward transform separably along x, y, z across `levels`,
    /// recursing only on the low-pass approximation subvolume `[0..nx>>l, 0..ny>>l, 0..nz>>l]`.
    pub(super) fn apply_separable_3d_forward<F>(
        data: &mut Array3<f64>,
        levels: usize,
        mut transform_1d: F,
    ) where
        F: FnMut(&mut [f64]),
    {
        let [nx, ny, nz] = data.shape();
        if nx == 0 || ny == 0 || nz == 0 {
            return;
        }
        let mut line = Vec::with_capacity(nx.max(ny).max(nz));

        for level in 0..levels {
            let x_size = (nx >> level).max(1);
            let y_size = (ny >> level).max(1);
            let z_size = (nz >> level).max(1);

            if x_size < 2 && y_size < 2 && z_size < 2 {
                break;
            }

            if x_size >= 2 {
                for j in 0..y_size {
                    for k in 0..z_size {
                        line.clear();
                        for i in 0..x_size {
                            line.push(data[[i, j, k]]);
                        }
                        transform_1d(&mut line);
                        for (i, &val) in line.iter().enumerate() {
                            data[[i, j, k]] = val;
                        }
                    }
                }
            }

            if y_size >= 2 {
                for i in 0..x_size {
                    for k in 0..z_size {
                        line.clear();
                        for j in 0..y_size {
                            line.push(data[[i, j, k]]);
                        }
                        transform_1d(&mut line);
                        for (j, &val) in line.iter().enumerate() {
                            data[[i, j, k]] = val;
                        }
                    }
                }
            }

            if z_size >= 2 {
                for i in 0..x_size {
                    for j in 0..y_size {
                        line.clear();
                        for k in 0..z_size {
                            line.push(data[[i, j, k]]);
                        }
                        transform_1d(&mut line);
                        for (k, &val) in line.iter().enumerate() {
                            data[[i, j, k]] = val;
                        }
                    }
                }
            }
        }
    }

    /// Apply a 1D inverse transform separably along z, y, x across `levels` in reverse order,
    /// mirroring [`Self::apply_separable_3d_forward`].
    pub(super) fn apply_separable_3d_inverse<F>(
        coeffs: &mut Array3<f64>,
        levels: usize,
        mut transform_1d: F,
    ) where
        F: FnMut(&mut [f64]),
    {
        let [nx, ny, nz] = coeffs.shape();
        if nx == 0 || ny == 0 || nz == 0 {
            return;
        }
        let mut line = Vec::with_capacity(nx.max(ny).max(nz));

        for level in (0..levels).rev() {
            let x_size = (nx >> level).max(1);
            let y_size = (ny >> level).max(1);
            let z_size = (nz >> level).max(1);

            if x_size < 2 && y_size < 2 && z_size < 2 {
                continue;
            }

            if z_size >= 2 {
                for i in 0..x_size {
                    for j in 0..y_size {
                        line.clear();
                        for k in 0..z_size {
                            line.push(coeffs[[i, j, k]]);
                        }
                        transform_1d(&mut line);
                        for (k, &val) in line.iter().enumerate() {
                            coeffs[[i, j, k]] = val;
                        }
                    }
                }
            }

            if y_size >= 2 {
                for i in 0..x_size {
                    for k in 0..z_size {
                        line.clear();
                        for j in 0..y_size {
                            line.push(coeffs[[i, j, k]]);
                        }
                        transform_1d(&mut line);
                        for (j, &val) in line.iter().enumerate() {
                            coeffs[[i, j, k]] = val;
                        }
                    }
                }
            }

            if x_size >= 2 {
                for j in 0..y_size {
                    for k in 0..z_size {
                        line.clear();
                        for i in 0..x_size {
                            line.push(coeffs[[i, j, k]]);
                        }
                        transform_1d(&mut line);
                        for (i, &val) in line.iter().enumerate() {
                            coeffs[[i, j, k]] = val;
                        }
                    }
                }
            }
        }
    }

    /// Threshold wavelet coefficients for compression
    pub fn threshold(&self, coeffs: &mut Array3<f64>, threshold: f64) {
        apply_inplace(coeffs, |c| if c.abs() < threshold { 0.0 } else { c });
    }

    /// Compute compression ratio
    #[must_use]
    pub fn compression_ratio(&self, coeffs: &Array3<f64>, threshold: f64) -> f64 {
        let total = coeffs.len();
        let nonzero = coeffs.iter().filter(|&&c| c.abs() >= threshold).count();

        total as f64 / nonzero.max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_zeroes_only_coefficients_below_threshold() {
        let wavelet = WaveletTransform::new(WaveletBasis::Haar, 1);
        let mut coeffs = Array3::from_shape_vec([2, 2, 1], vec![-0.2, -0.05, 0.0, 0.3])
            .expect("invariant: shape matches coefficient count");

        wavelet.threshold(&mut coeffs, 0.1);

        assert_eq!(coeffs[[0, 0, 0]], -0.2);
        assert_eq!(coeffs[[0, 1, 0]], 0.0);
        assert_eq!(coeffs[[1, 0, 0]], 0.0);
        assert_eq!(coeffs[[1, 1, 0]], 0.3);
    }

    #[test]
    fn haar_forward_inverse_round_trip_preserves_field() {
        let wavelet = WaveletTransform::new(WaveletBasis::Haar, 2);
        let input = Array3::from_shape_fn([4, 4, 2], |[i, j, k]| {
            (i as f64).mul_add(0.5, (j * 3 + k) as f64)
        });

        let coefficients = wavelet.forward(&input).expect("Haar forward transform");
        let reconstructed = wavelet
            .inverse(&coefficients)
            .expect("Haar inverse transform");

        assert!(input
            .iter()
            .zip(reconstructed.iter())
            .all(|(&expected, &actual)| (expected - actual).abs() < 1e-12));
    }

    fn max_abs_diff(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    fn synthetic_field(shape: [usize; 3]) -> Array3<f64> {
        Array3::from_shape_fn(shape, |[i, j, k]| {
            ((i as f64) * 0.37).sin() + ((j as f64) * 0.71).cos() * 0.5 + (k as f64) * 0.13
        })
    }

    #[test]
    fn daubechies_round_trip_even_odd_and_multilevel() {
        for order in [2, 4] {
            for shape in [[8, 8, 4], [5, 7, 9], [16, 1, 1], [65, 1, 1]] {
                for levels in [1, 2, 3] {
                    let wt = WaveletTransform::new(WaveletBasis::Daubechies(order), levels);
                    let input = synthetic_field(shape);
                    let coeffs = wt.forward(&input).expect("Daubechies forward");
                    let recon = wt.inverse(&coeffs).expect("Daubechies inverse");
                    let err = max_abs_diff(&input, &recon);
                    assert!(
                        err < 1e-12,
                        "Daubechies({order}) shape={shape:?} levels={levels} max err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn daubechies_honors_levels_on_approx_subband() {
        let input = synthetic_field([16, 1, 1]);
        let l1 = WaveletTransform::new(WaveletBasis::Daubechies(4), 1)
            .forward(&input)
            .expect("level 1");
        let l2 = WaveletTransform::new(WaveletBasis::Daubechies(4), 2)
            .forward(&input)
            .expect("level 2");

        // Detail band [8..16] must be untouched by level 2
        for i in 8..16 {
            assert_eq!(l1[[i, 0, 0]], l2[[i, 0, 0]]);
        }
        // Approx band [0..8] must be further transformed by level 2
        let approx_diff = (0..8)
            .map(|i| (l1[[i, 0, 0]] - l2[[i, 0, 0]]).abs())
            .fold(0.0_f64, f64::max);
        assert!(approx_diff > 1e-6, "level 2 must transform approx subband");
    }

    #[test]
    fn cdf_round_trip_even_odd_and_multilevel() {
        for (p, q) in [(5, 3), (9, 7), (3, 1)] {
            for shape in [[8, 8, 4], [5, 7, 9], [16, 1, 1], [65, 1, 1]] {
                for levels in [1, 2, 3] {
                    let wt = WaveletTransform::new(WaveletBasis::CDF(p, q), levels);
                    let input = synthetic_field(shape);
                    let coeffs = wt.forward(&input).expect("CDF forward");
                    let recon = wt.inverse(&coeffs).expect("CDF inverse");
                    let err = max_abs_diff(&input, &recon);
                    assert!(
                        err < 1e-11,
                        "CDF({p},{q}) shape={shape:?} levels={levels} max err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn cdf_preserves_constant_field_and_zero_detail() {
        let input = Array3::from_elem([16, 1, 1], 1.0);
        let c53 = WaveletTransform::new(WaveletBasis::CDF(5, 3), 1)
            .forward(&input)
            .expect("CDF 5/3 forward");
        for i in 0..8 {
            assert!((c53[[i, 0, 0]] - 1.0).abs() < 1e-12);
        }
        for i in 8..16 {
            assert!(c53[[i, 0, 0]].abs() < 1e-12);
        }

        let c97 = WaveletTransform::new(WaveletBasis::CDF(9, 7), 1)
            .forward(&input)
            .expect("CDF 9/7 forward");
        for i in 8..16 {
            assert!(
                c97[[i, 0, 0]].abs() < 1e-11,
                "CDF 9/7 detail[{i}] = {}",
                c97[[i, 0, 0]]
            );
        }
    }
}
