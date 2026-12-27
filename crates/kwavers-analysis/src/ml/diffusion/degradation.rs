//! Convolutional degradation operators `H` for the DDRM sampler.
//!
//! The forward model of Zhang et al. (arXiv:2612.24563, §3.1) is
//! `s = H·o + n` with a *spatially invariant* (convolutional) `H` — the
//! system point-spread function. A circular convolution is diagonalised
//! by the Fourier basis, so the singular-value decomposition DDRM needs
//! costs one Apollo-FFT of the PSF instead of a dense SVD:
//!
//! ```text
//! H = U* · diag(ĥ) · U,   s_k = |ĥ_k|,
//! ```
//!
//! where `U` is the unitary 2-D DFT and `ĥ` the (unnormalised) DFT of
//! the PSF. All spectral quantities in this module live in the unitary
//! basis, in which white observation noise of level `γ` stays white with
//! level `γ`, and the pseudo-inverse observation of DDRM is
//! `ȳ_k = û_k / ĥ_k` with per-bin noise level `ν_k = γ / s_k`.
//!
//! Boundary conditions are periodic (circular convolution), matching the
//! FFT-diagonalisation the paper's formulation assumes (§3.2).

use apollo::Complex64;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use leto::Array2;

/// A convolutional (spatially invariant) degradation `H` on a 2-D field,
/// stored as its Fourier transfer function.
#[derive(Debug, Clone)]
pub struct ConvolutionalDegradation {
    nx: usize,
    ny: usize,
    /// Raw (unnormalised-DFT) transfer values `ĥ_k`, row-major over the
    /// `(nx, ny)` frequency grid. In the unitary basis these are exactly
    /// the multipliers of `H`, so `singular_values()[k] = |ĥ_k|`.
    transfer: Vec<Complex64>,
    singular: Vec<f64>,
}

impl ConvolutionalDegradation {
    /// The identity degradation `H = I` (paper Cases 1–2).
    ///
    /// # Errors
    ///
    /// Returns a validation error when a dimension is zero.
    pub fn identity(shape: (usize, usize)) -> KwaversResult<Self> {
        check_shape(shape)?;
        let n = shape.0 * shape.1;
        Self::from_transfer_function(shape, vec![Complex64::new(1.0, 0.0); n])
    }

    /// Build `H` from its Fourier transfer function on the `(nx, ny)`
    /// frequency grid (row-major, unnormalised-DFT convention: the
    /// multiplier of the unitary-basis coefficients).
    ///
    /// # Errors
    ///
    /// Returns a validation error when a dimension is zero or the
    /// transfer length differs from `nx · ny`.
    pub fn from_transfer_function(
        shape: (usize, usize),
        transfer: Vec<Complex64>,
    ) -> KwaversResult<Self> {
        check_shape(shape)?;
        let n = shape.0 * shape.1;
        if transfer.len() != n {
            return Err(KwaversError::Validation(
                ValidationError::DimensionMismatch {
                    expected: format!("transfer length {n}"),
                    actual: format!("transfer length {}", transfer.len()),
                },
            ));
        }
        let singular = transfer.iter().map(|h| h.norm()).collect();
        Ok(Self {
            nx: shape.0,
            ny: shape.1,
            transfer,
            singular,
        })
    }

    /// Build `H` from a spatial point-spread function given on the same
    /// `(nx, ny)` grid as the fields it acts on (circular convolution;
    /// the PSF origin is element `(0, 0)`).
    ///
    /// # Errors
    ///
    /// Returns a validation error when a dimension is zero or the PSF
    /// length differs from `nx · ny`.
    pub fn from_psf(shape: (usize, usize), psf: &[f64]) -> KwaversResult<Self> {
        check_shape(shape)?;
        let n = shape.0 * shape.1;
        if psf.len() != n {
            return Err(KwaversError::Validation(
                ValidationError::DimensionMismatch {
                    expected: format!("psf length {n}"),
                    actual: format!("psf length {}", psf.len()),
                },
            ));
        }
        // Raw DFT of the PSF = √N · (unitary DFT).
        let scale = (n as f64).sqrt();
        let transfer = unitary_fft2(psf, shape)
            .iter()
            .map(|c| *c * scale)
            .collect();
        Self::from_transfer_function(shape, transfer)
    }

    /// Anisotropic Gaussian blur: separable Gaussian PSF with standard
    /// deviation `sigma_axi` along the first axis and `sigma_lat` along
    /// the second, normalised to unit DC gain. This is the blur family of
    /// the paper's synthetic Cases 3–4 (σ = 0.8 px and σ = 1.2 px; the
    /// paper's axial kernel additionally carries a cosine modulation,
    /// which a caller supplies exactly through [`Self::from_psf`]).
    ///
    /// # Errors
    ///
    /// Returns a validation error when a dimension is zero or a `sigma`
    /// is not positive and finite.
    pub fn gaussian_blur(
        shape: (usize, usize),
        sigma_lat: f64,
        sigma_axi: f64,
    ) -> KwaversResult<Self> {
        check_shape(shape)?;
        for (name, sigma) in [("sigma_lat", sigma_lat), ("sigma_axi", sigma_axi)] {
            if !(sigma > 0.0 && sigma.is_finite()) {
                return Err(KwaversError::Validation(ValidationError::InvalidValue {
                    parameter: name.to_owned(),
                    value: sigma,
                    reason: "Gaussian blur width must be positive and finite".to_owned(),
                }));
            }
        }
        let (nx, ny) = shape;
        let mut psf = vec![0.0_f64; nx * ny];
        let mut sum = 0.0_f64;
        for i in 0..nx {
            let di = wrapped_distance(i, nx);
            let g_axi = (-di * di / (2.0 * sigma_axi * sigma_axi)).exp();
            for j in 0..ny {
                let dj = wrapped_distance(j, ny);
                let g_lat = (-dj * dj / (2.0 * sigma_lat * sigma_lat)).exp();
                let v = g_axi * g_lat;
                psf[i * ny + j] = v;
                sum += v;
            }
        }
        for v in &mut psf {
            *v /= sum;
        }
        Self::from_psf(shape, &psf)
    }

    /// Field shape `(nx, ny)` this operator acts on.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Singular values `s_k = |ĥ_k|` on the frequency grid, row-major.
    #[must_use]
    pub fn singular_values(&self) -> &[f64] {
        &self.singular
    }

    /// Apply `H` to a spatial field: `y = H·x` (circular convolution with
    /// the PSF), via Apollo-FFT.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the field length differs from
    /// `nx · ny`.
    pub fn apply(&self, x: &[f64]) -> KwaversResult<Vec<f64>> {
        self.check_field(x)?;
        let spec = unitary_fft2(x, (self.nx, self.ny));
        // Convolution theorem in the unitary basis: û_{Hx} = ĥ ⊙ û_x,
        // with ĥ the raw DFT of the PSF (see module docs).
        let out_spec: Vec<Complex64> = spec
            .iter()
            .zip(&self.transfer)
            .map(|(u, h)| *u * *h)
            .collect();
        Ok(unitary_ifft2_real(&out_spec, (self.nx, self.ny)))
    }

    /// The DDRM pseudo-inverse observation in the unitary spectral
    /// basis: `ȳ_k = û_k / ĥ_k` where `û` is the unitary DFT of `y`, and
    /// `ȳ_k = 0` on bins where `ĥ_k = 0` (unmeasured bins carry no
    /// observation). Per-bin noise level there is `γ / s_k`.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the field length differs from
    /// `nx · ny`.
    pub fn spectral_observation(&self, y: &[f64]) -> KwaversResult<Vec<Complex64>> {
        self.check_field(y)?;
        let u = unitary_fft2(y, (self.nx, self.ny));
        let out = u
            .iter()
            .zip(&self.transfer)
            .map(|(uk, h)| {
                let s2 = h.re * h.re + h.im * h.im;
                if s2 == 0.0 {
                    Complex64::new(0.0, 0.0)
                } else {
                    // û / ĥ = û · conj(ĥ) / |ĥ|².
                    Complex64::new(
                        (uk.re * h.re + uk.im * h.im) / s2,
                        (uk.im * h.re - uk.re * h.im) / s2,
                    )
                }
            })
            .collect();
        Ok(out)
    }

    fn check_field(&self, x: &[f64]) -> KwaversResult<()> {
        let n = self.nx * self.ny;
        if x.len() != n {
            return Err(KwaversError::Validation(
                ValidationError::DimensionMismatch {
                    expected: format!("field length {n}"),
                    actual: format!("field length {}", x.len()),
                },
            ));
        }
        Ok(())
    }
}

fn check_shape(shape: (usize, usize)) -> KwaversResult<()> {
    if shape.0 == 0 || shape.1 == 0 {
        return Err(KwaversError::Validation(
            ValidationError::InvalidParameter {
                parameter: "shape".to_owned(),
                reason: format!("field dimensions must be non-zero, got {shape:?}"),
            },
        ));
    }
    Ok(())
}

/// Shortest distance from index `0` on a ring of length `n`
/// (the PSF of a circular convolution is centred on index 0).
fn wrapped_distance(i: usize, n: usize) -> f64 {
    let d = i.min(n - i);
    d as f64
}

/// Unitary 2-D DFT of a real field: `û = F(x)/√N` via Apollo-FFT, so
/// white noise keeps its level and `U` is an isometry.
pub(crate) fn unitary_fft2(x: &[f64], shape: (usize, usize)) -> Vec<Complex64> {
    let (nx, ny) = shape;
    let n = nx * ny;
    let data: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let arr = Array2::from_shape_vec((nx, ny), data)
        .expect("invariant: field length validated by callers");
    let out = apollo::fft_2d_complex(&arr);
    let scale = 1.0 / (n as f64).sqrt();
    out.iter().map(|c| *c * scale).collect()
}

/// Inverse unitary 2-D DFT: `x = √N · F⁻¹(û)` (Apollo's inverse carries
/// the `1/N` normalisation), returning the full complex field.
pub(crate) fn unitary_ifft2(coeffs: &[Complex64], shape: (usize, usize)) -> Vec<Complex64> {
    let (nx, ny) = shape;
    let n = nx * ny;
    let arr = Array2::from_shape_vec((nx, ny), coeffs.to_vec())
        .expect("invariant: coefficient length validated by callers");
    let out = apollo::ifft_2d_complex(&arr);
    let scale = (n as f64).sqrt();
    out.iter().map(|c| *c * scale).collect()
}

/// Inverse unitary 2-D DFT of a Hermitian spectrum, returning the real
/// spatial field (the imaginary part is zero up to round-off).
pub(crate) fn unitary_ifft2_real(coeffs: &[Complex64], shape: (usize, usize)) -> Vec<f64> {
    unitary_ifft2(coeffs, shape).iter().map(|c| c.re).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(nx: usize, ny: usize) -> Vec<f64> {
        (0..nx * ny)
            .map(|i| ((i * 31 % 11) as f64) / 5.0 - 1.0)
            .collect()
    }

    #[test]
    fn unitary_fft_round_trip_is_identity() {
        let shape = (4, 5);
        let x = field(shape.0, shape.1);
        let back = unitary_ifft2_real(&unitary_fft2(&x, shape), shape);
        for (a, b) in back.iter().zip(&x) {
            assert!((a - b).abs() < 1e-12, "round trip: {a} vs {b}");
        }
    }

    #[test]
    fn unitary_fft_preserves_white_noise_level() {
        // Parseval: Σ|û|² = Σ|x|² for the unitary transform.
        let shape = (8, 8);
        let x = field(shape.0, shape.1);
        let u = unitary_fft2(&x, shape);
        let e_spec: f64 = u.iter().map(|c| c.re * c.re + c.im * c.im).sum();
        let e_spat: f64 = x.iter().map(|v| v * v).sum();
        assert!((e_spec - e_spat).abs() < 1e-9);
    }

    #[test]
    fn apply_matches_direct_circular_convolution() {
        let shape = (5, 5);
        // A small asymmetric PSF on the 5×5 ring (origin at (0,0)).
        let mut psf = vec![0.0_f64; 25];
        psf[0] = 0.5;
        psf[1] = 0.25;
        psf[5] = 0.125;
        psf[24] = 0.125; // wraps to offset (−1, −1)
        let h = ConvolutionalDegradation::from_psf(shape, &psf).expect("psf");
        let x = field(shape.0, shape.1);
        let got = h.apply(&x).expect("apply");
        // Direct circular convolution.
        let (nx, ny) = shape;
        let mut expect = vec![0.0_f64; 25];
        for i in 0..nx {
            for j in 0..ny {
                let mut acc = 0.0;
                for a in 0..nx {
                    for b in 0..ny {
                        let xi = (i + nx - a) % nx;
                        let xj = (j + ny - b) % ny;
                        acc += psf[a * ny + b] * x[xi * ny + xj];
                    }
                }
                expect[i * ny + j] = acc;
            }
        }
        for (g, e) in got.iter().zip(&expect) {
            assert!((g - e).abs() < 1e-12, "convolution: {g} vs {e}");
        }
    }

    #[test]
    fn spectral_observation_for_identity_is_the_unitary_spectrum() {
        let shape = (4, 4);
        let h = ConvolutionalDegradation::identity(shape).expect("identity");
        let y = field(shape.0, shape.1);
        let ybar = h.spectral_observation(&y).expect("spectral obs");
        let u = unitary_fft2(&y, shape);
        for (a, b) in ybar.iter().zip(&u) {
            assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
        }
    }

    #[test]
    fn gaussian_blur_preserves_constant_fields() {
        let shape = (12, 10);
        let h = ConvolutionalDegradation::gaussian_blur(shape, 1.2, 0.8).expect("blur");
        let x = vec![0.7_f64; shape.0 * shape.1];
        let y = h.apply(&x).expect("apply");
        assert!(y.iter().all(|&v| (v - 0.7).abs() < 1e-12));
    }

    #[test]
    fn invalid_inputs_are_refused() {
        assert!(ConvolutionalDegradation::identity((0, 4)).is_err());
        assert!(ConvolutionalDegradation::from_psf((2, 2), &[1.0, 2.0]).is_err());
        assert!(ConvolutionalDegradation::gaussian_blur((4, 4), 0.0, 1.0).is_err());
        assert!(ConvolutionalDegradation::gaussian_blur((4, 4), 1.0, f64::NAN).is_err());
        let h = ConvolutionalDegradation::identity((2, 2)).expect("identity");
        assert!(h.apply(&[1.0, 2.0]).is_err());
    }
}
