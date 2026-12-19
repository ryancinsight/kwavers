//! Plug-and-Play (PnP) priors for iterative reconstruction.
//!
//! Modern MRI (compressed sensing; Lustig et al. 2007) and CT (model-based
//! iterative reconstruction, MBIR) reconstruct by alternating a data-fidelity
//! step with an edge-preserving **denoiser** applied to the image estimate — the
//! Plug-and-Play paradigm (Venkatakrishnan et al. 2013; Romano et al. 2017, RED).
//! The same idea transfers to ultrasound FWI: between FWI gradient updates, denoise
//! the model with a TV proximal operator to suppress streak/checkerboard artefacts
//! while preserving tissue boundaries.
//!
//! This module provides the canonical PnP prior: the **ROF total-variation
//! denoiser**, the proximal map of `λ·TV`, solved on Chambolle's (2004) dual
//! by the shared, gap-certified [`super::TvProximal`]:
//! ```text
//! prox_{λ TV}(f) = argmin_u  ½‖u − f‖² + λ·TV(u).
//! ```

use super::regularization::{TvCertificate, TvProximal};
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

/// Edge-preserving TV denoiser: the proximal operator of `λ·TV` with
/// isotropic differences along all three axes (a 2-D image is `nz = 1`),
/// the canonical Plug-and-Play / compressed-sensing prior. It is the shared
/// [`TvProximal`] (Beck–Teboulle 2009 FGP on Chambolle's 2004 dual), so the
/// PnP prior, photoacoustic TV-ISTA and regularized SIRT use one operator.
///
/// - `image`: the field to denoise (e.g. an FWI sound-speed estimate).
/// - `weight` (`λ ≥ 0`): TV strength; larger ⇒ flatter (more denoising). `0`
///   returns a copy.
/// - `iterations`: cap on dual iterations (20–100 typical for PnP); the solve
///   stops earlier once its relative duality gap reaches `1e-10`. A PnP
///   denoiser is usually inexact, so the cap normally ends the solve: the
///   returned [`TvCertificate`] says whether it did (`certified`) and bounds
///   the distance to the exact prox (`error_bound`), for the caller to judge
///   or report.
/// - `frozen`: optional mask; `true` voxels are left exactly equal to `image`
///   (e.g. a known, fixed skull) and excluded from the difference stencils so the
///   high-contrast boundary is not smeared into the reconstructed region.
///
/// Returns the denoised image and the certificate of its prox solve.
///
/// # Errors
/// Returns `Err` if `frozen` has a shape differing from `image`, `weight` is
/// not finite and nonnegative, or `image` is not finite.
pub fn tv_denoise_chambolle(
    image: &Array3<f64>,
    weight: f64,
    iterations: usize,
    frozen: Option<&Array3<bool>>,
) -> KwaversResult<(Array3<f64>, TvCertificate)> {
    let shape = image.shape();
    let mut prox = TvProximal::new(shape)?.with_max_iterations(iterations);
    if let Some(mask) = frozen {
        if mask.shape() != shape {
            return Err(KwaversError::InvalidInput(format!(
                "frozen mask shape {:?} must match image shape {shape:?}",
                mask.shape()
            )));
        }
        prox = prox.with_frozen(&mask.iter().copied().collect::<Vec<_>>())?;
    }
    let samples: Vec<f64> = image.iter().copied().collect();
    let solution = prox.apply(&samples, weight, &mut Vec::new())?;
    let certificate = solution.certificate();
    let image = Array3::from_shape_vec(shape, solution.image)
        .map_err(|error| KwaversError::InvalidInput(format!("TV denoiser output: {error}")))?;
    Ok((image, certificate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use leto::Array3;

    /// TV denoising of a noisy piecewise-constant image moves it closer to the
    /// clean image while preserving the central edge (a flat-region/edge test).
    #[test]
    fn tv_denoise_reduces_noise_and_preserves_edge() {
        let (nx, ny) = (40usize, 40);
        let mut clean = Array3::zeros([nx, ny, 1]);
        for j in 0..ny {
            for i in 0..nx {
                clean[[i, j, 0]] = if i < nx / 2 { 1.0 } else { 2.0 }; // step edge
            }
        }
        // Deterministic pseudo-noise.
        let mut lcg: u64 = 0x1234_5678_9abc_def1;
        let mut noisy = clean.clone();
        for v in noisy.iter_mut() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            // Zero-mean uniform noise in [−0.25, 0.25].
            let u = 2.0 * (((lcg >> 33) as f64) / ((1u64 << 31) as f64)) - 1.0;
            *v += 0.25 * u;
        }

        let err = |a: &Array3<f64>| {
            a.iter()
                .zip(clean.iter())
                .map(|(x, c)| {
                    let d = x - c;
                    d * d
                })
                .sum::<f64>()
                .sqrt()
        };
        let noisy_err = err(&noisy);
        let den = tv_denoise_chambolle(&noisy, 0.4, 200, None).unwrap().0;
        let den_err = err(&den);
        assert!(
            den_err < 0.6 * noisy_err,
            "TV denoise must reduce error vs clean: noisy={noisy_err:.4}, denoised={den_err:.4}"
        );
        // Edge contrast preserved: mean(right half) − mean(left half) ≈ 1.0.
        let mean = |lo: usize, hi: usize| -> f64 {
            let mut s = 0.0;
            let mut n = 0;
            for j in 5..ny - 5 {
                for i in lo..hi {
                    s += den[[i, j, 0]];
                    n += 1;
                }
            }
            s / n as f64
        };
        let contrast = mean(nx / 2 + 4, nx - 4) - mean(4, nx / 2 - 4);
        assert!(
            (contrast - 1.0).abs() < 0.1,
            "edge contrast must be preserved (~1.0); got {contrast:.4}"
        );
    }

    /// `weight = 0` is a no-op; frozen voxels are left untouched.
    #[test]
    fn zero_weight_and_frozen_are_identity() {
        let mut img = Array3::zeros([8, 8, 1]);
        for (n, v) in img.iter_mut().enumerate() {
            *v = (n % 5) as f64;
        }
        let (same, certificate) = tv_denoise_chambolle(&img, 0.0, 10, None).unwrap();
        assert_eq!(same, img);
        assert!(certificate.certified && certificate.error_bound == 0.0);

        let mut frozen = Array3::from_elem((8, 8, 1), false);
        frozen[[2, 2, 0]] = true;
        let out = tv_denoise_chambolle(&img, 0.2, 20, Some(&frozen))
            .unwrap()
            .0;
        assert_eq!(
            out[[2, 2, 0]],
            img[[2, 2, 0]],
            "frozen voxel must be unchanged"
        );
    }

    /// The prior couples slices: a step across z is shrunk like the 1-D ROF
    /// solution (each plateau moves `λ/n`), where the former in-plane,
    /// per-slice denoiser returned it unchanged (kwavers#1869).
    #[test]
    fn tv_denoise_regularizes_across_slices() {
        let image = Array3::from_shape_fn([3, 3, 8], |[_, _, k]| f64::from(u8::from(k >= 4)));
        let (out, certificate) = tv_denoise_chambolle(&image, 1.0, 5_000, None).unwrap();
        assert!(certificate.certified, "{certificate:?}");
        for ([_, _, k], &value) in out.indexed_iter() {
            let expected = if k >= 4 { 0.75 } else { 0.25 };
            assert!((value - expected).abs() < 1e-6, "k = {k}: {value}");
        }
    }

    /// A cap that cuts the solve short is returned to the caller, uncertified
    /// with a finite distance bound, instead of only being logged.
    #[test]
    fn capped_denoise_reports_an_uncertified_certificate() {
        let image =
            Array3::from_shape_fn([12, 12, 6], |[i, j, k]| ((i * 7 + j * 3 + k) % 5) as f64);
        let (_, certificate) = tv_denoise_chambolle(&image, 0.5, 2, None).unwrap();
        assert!(!certificate.certified);
        assert_eq!(certificate.iterations, 2);
        assert!(certificate.error_bound.is_finite() && certificate.error_bound > 0.0);
    }

    #[test]
    fn tv_denoise_rejects_a_mismatched_mask() {
        let image = Array3::zeros([4, 4, 1]);
        let mask = Array3::from_elem([4, 4, 2], false);
        assert!(tv_denoise_chambolle(&image, 0.1, 10, Some(&mask)).is_err());
    }
}
