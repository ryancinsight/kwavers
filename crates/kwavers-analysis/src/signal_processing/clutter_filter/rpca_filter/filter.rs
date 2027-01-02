//! The ADMM solver: [`RpcaFilter`], its decomposition result, and the
//! elementwise update helpers.

use eunomia::Complex64;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array2;

use super::svt::singular_value_threshold;
use super::RpcaConfig;

/// Result of an RPCA decomposition of one Casorati matrix.
#[derive(Debug, Clone)]
pub struct RpcaDecomposition {
    /// Low-rank component `C` (tissue clutter), same shape as the input.
    pub low_rank: Array2<Complex64>,
    /// Sparse component `B` (blood signal), same shape as the input.
    pub sparse: Array2<Complex64>,
    /// ADMM iterations performed.
    pub iterations: usize,
    /// Final relative primal residual `‖X − C − B‖_F / ‖X‖_F`.
    pub relative_residual: f64,
    /// Whether the residual reached the configured tolerance.
    pub converged: bool,
    /// The `λ` used for this decomposition.
    pub lambda: f64,
    /// The `μ` used for this decomposition.
    pub mu: f64,
}

/// ADMM robust-PCA clutter filter over complex Casorati matrices.
#[derive(Debug, Clone)]
pub struct RpcaFilter {
    config: RpcaConfig,
}

impl RpcaFilter {
    /// Create a filter with the given configuration.
    ///
    /// # Errors
    /// - Propagates the `KwaversError` from configuration validation.
    pub fn new(config: RpcaConfig) -> KwaversResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// The active configuration.
    #[must_use]
    pub fn config(&self) -> &RpcaConfig {
        &self.config
    }

    /// Decompose a Casorati matrix `X` (pixels × slow-time frames) into
    /// low-rank clutter and sparse blood components.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` when the matrix is empty or
    ///   contains non-finite samples.
    /// - Propagates numerical failures from the Hermitian eigensolver.
    pub fn decompose(
        &self,
        casorati: &Array2<Complex64>,
    ) -> KwaversResult<RpcaDecomposition> {
        let [pixels, frames] = casorati.shape();
        if pixels == 0 || frames == 0 {
            return Err(KwaversError::InvalidInput(
                "RPCA requires a non-empty Casorati matrix".to_owned(),
            ));
        }
        if !casorati.iter().copied().all(Complex64::is_finite) {
            return Err(KwaversError::InvalidInput(
                "RPCA requires finite I/Q samples".to_owned(),
            ));
        }

        let lambda = self
            .config
            .lambda
            .unwrap_or_else(|| 1.0 / (pixels.max(frames) as f64).sqrt());
        let entrywise_l1: f64 = casorati.iter().map(|z| z.norm()).sum();
        let mu = self.config.mu.unwrap_or_else(|| {
            (pixels * frames) as f64 / (4.0 * entrywise_l1.max(f64::MIN_POSITIVE))
        });
        let norm_x = frobenius_norm(casorati);
        if norm_x == 0.0 {
            return Ok(RpcaDecomposition {
                low_rank: casorati.clone(),
                sparse: Array2::zeros((pixels, frames)),
                iterations: 0,
                relative_residual: 0.0,
                converged: true,
                lambda,
                mu,
            });
        }

        let zero = Complex64::new(0.0, 0.0);
        let mut low_rank = Array2::from_elem((pixels, frames), zero);
        let mut sparse = Array2::from_elem((pixels, frames), zero);
        let mut multiplier = Array2::from_elem((pixels, frames), zero);
        let mut relative_residual = 1.0;
        let mut iterations = 0;
        let mut converged = false;

        for iteration in 1..=self.config.max_iterations {
            iterations = iteration;
            // C-update: SVT_{1/μ}(X − B + Y/μ).
            let arg = combine(casorati, &sparse, &multiplier, -1.0, 1.0 / mu);
            low_rank = singular_value_threshold(&arg, 1.0 / mu)?;
            // B-update: soft_{λ/μ}(X − C + Y/μ).
            let arg = combine(casorati, &low_rank, &multiplier, -1.0, 1.0 / mu);
            sparse = soft_threshold(&arg, lambda / mu);
            // Residual and multiplier update: Y ← Y + μ(X − C − B).
            let mut norm_sq = 0.0;
            for ((m, &xv), (&lv, &sv)) in multiplier
                .iter_mut()
                .zip(casorati.iter())
                .zip(low_rank.iter().zip(sparse.iter()))
            {
                let r = xv - lv - sv;
                *m += r * mu;
                norm_sq += r.norm_sqr();
            }
            relative_residual = norm_sq.sqrt() / norm_x;
            if relative_residual < self.config.tolerance {
                converged = true;
                break;
            }
        }

        Ok(RpcaDecomposition {
            low_rank,
            sparse,
            iterations,
            relative_residual,
            converged,
            lambda,
            mu,
        })
    }

    /// Decompose and return only the sparse (blood) component.
    ///
    /// # Errors
    /// - Propagates the errors of [`RpcaFilter::decompose`].
    pub fn filter(&self, casorati: &Array2<Complex64>) -> KwaversResult<Array2<Complex64>> {
        Ok(self.decompose(casorati)?.sparse)
    }
}

/// `x + a·u + b·v`, elementwise.
fn combine(
    x: &Array2<Complex64>,
    u: &Array2<Complex64>,
    v: &Array2<Complex64>,
    a: f64,
    b: f64,
) -> Array2<Complex64> {
    let mut out = x.clone();
    for (o, (&uu, &vv)) in out.iter_mut().zip(u.iter().zip(v.iter())) {
        *o += uu * a + vv * b;
    }
    out
}

/// Complex soft thresholding: `z ↦ max(|z| − τ, 0) · z / |z|`.
fn soft_threshold(x: &Array2<Complex64>, tau: f64) -> Array2<Complex64> {
    let mut out = x.clone();
    for z in out.iter_mut() {
        let magnitude = z.norm();
        if magnitude <= tau {
            *z = Complex64::new(0.0, 0.0);
        } else {
            *z *= (magnitude - tau) / magnitude;
        }
    }
    out
}

fn frobenius_norm(x: &Array2<Complex64>) -> f64 {
    x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}
