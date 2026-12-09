//! Reverse Time Migration Implementation
//!
//! RTM algorithm implementation following GRASP principles
//! Reference: Baysal et al. (1983): "Reverse time migration"

use super::parameters::{ImagingCondition, RtmSettings};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::Array3;
use moirai_parallel::{enumerate_mut_with, Adaptive};

/// Reverse Time Migration processor
/// Follows Single Responsibility Principle - only handles RTM computations
#[derive(Debug)]
pub struct RtmProcessor {
    settings: RtmSettings,
}

impl RtmProcessor {
    /// Create new RTM processor with specified settings
    #[must_use]
    pub fn new(settings: RtmSettings) -> Self {
        Self { settings }
    }

    /// Compute the RTM image for a single pair of pre-accumulated snapshot fields.
    ///
    /// # Contract
    ///
    /// `source_wavefield` and `receiver_wavefield` must be 3-D arrays of shape
    /// `(nx, ny, nz)` representing the *pre-accumulated* forward and backward
    /// pressure fields respectively.  Each field is typically the result of
    /// summing per-time-step snapshots externally before calling this function,
    /// or the single snapshot of a time-domain forward/backward solver at the
    /// desired correlation lag.
    ///
    /// For full time-domain multi-shot RTM with internally driven propagation,
    /// use [`crate::inverse::reconstruction::seismic::ReverseTimeMigration::migrate_shot`] from the
    /// `reconstruction::seismic::rtm` module, which performs 4th-order FD
    /// propagation and time-step accumulation internally.
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    /// Reference: Baysal et al. (1983), *Geophysics* **48**(11), 1514–1524.
    pub fn migrate(
        &self,
        source_wavefield: &Array3<f64>,
        receiver_wavefield: &Array3<f64>,
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        // Initialize image with grid dimensions
        let mut image = Array3::zeros(grid.dimensions());

        // Apply imaging condition
        match self.settings.imaging_condition {
            ImagingCondition::ZeroLag => {
                Self::apply_zero_lag_correlation(&mut image, source_wavefield, receiver_wavefield);
            }
            ImagingCondition::Normalized => {
                Self::apply_normalized_correlation(
                    &mut image,
                    source_wavefield,
                    receiver_wavefield,
                )?;
            }
        }

        // Apply post-processing filters
        if self.settings.apply_laplacian {
            Self::apply_laplacian_filter(&mut image, grid);
        }

        Ok(image)
    }

    /// Apply zero-lag cross-correlation imaging condition.
    ///
    /// Accumulates `S(x)·R(x)` into the image buffer (`+=`), consistent with
    /// the multi-shot definition `I(x) = Σ_{shots} S(x)·R(x)`.
    ///
    /// For a freshly initialised zero buffer (as produced by [`migrate`]) a
    /// single call is equivalent to assignment; using `+=` makes the operation
    /// compositionally correct if the buffer is pre-loaded or reused.
    ///
    /// [`migrate`]: RtmProcessor::migrate
    fn apply_zero_lag_correlation(
        image: &mut Array3<f64>,
        source_wavefield: &Array3<f64>,
        receiver_wavefield: &Array3<f64>,
    ) {
        if let (Some(image), Some(source), Some(receiver)) = (
            image.as_slice_mut(),
            source_wavefield.as_slice(),
            receiver_wavefield.as_slice(),
        ) {
            enumerate_mut_with::<Adaptive, _, _>(image, |index, img| {
                *img += source[index] * receiver[index];
            });
        } else {
            leto_ops::zip_mut_with(
                image.view_mut(),
                (&source_wavefield.view(), &receiver_wavefield.view()),
                |img, (src, rcv)| {
                    *img += *src * *rcv;
                },
            )
            .expect("invariant: RTM correlation field shapes asserted equal");
        }
    }

    /// Apply source-illumination-compensated imaging condition.
    ///
    /// # Mathematical specification
    ///
    /// For pre-accumulated snapshot inputs `S(x)` (forward) and `R(x)` (backward):
    ///
    /// ```text
    /// I_norm(x) = S(x)·R(x) / (S²(x) + ε)
    /// ```
    ///
    /// This is the single-snapshot form of the multi-shot accumulation:
    ///
    /// ```text
    /// I_norm(x) = [Σ_t S(x,t)·R(x,t)] / [Σ_t S²(x,t) + ε]
    /// ```
    ///
    /// Source-only denominator (not `√(Σ S² · Σ R²)`) follows Zhang & Sun (2009):
    /// normalising by source illumination preserves reflectivity amplitude while
    /// compensating for uneven illumination.  The `√(Σ S² · Σ R²)` denominator
    /// collapses the image to normalised cross-correlation (cos θ ∈ [−1,1]) and
    /// loses all amplitude information — that is a coherence measure, not an
    /// image.
    ///
    /// Reference: Zhang, Y. & Sun, J. (2009).  Practical issues in reverse time
    /// migration: true amplitude gathers, noise removal and harmonic-source
    /// encoding.  *The Leading Edge* **28**(4), 446–452.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_normalized_correlation(
        image: &mut Array3<f64>,
        source_wavefield: &Array3<f64>,
        receiver_wavefield: &Array3<f64>,
    ) -> KwaversResult<()> {
        // I_norm(x) = S(x)·R(x) / (Φ(x) + ε)
        if let (Some(image), Some(source), Some(receiver)) = (
            image.as_slice_mut(),
            source_wavefield.as_slice(),
            receiver_wavefield.as_slice(),
        ) {
            enumerate_mut_with::<Adaptive, _, _>(image, |index, img| {
                let src = source[index];
                let phi = src * src;
                *img = if phi > f64::EPSILON {
                    src * receiver[index] / phi
                } else {
                    0.0
                };
            });
        } else {
            leto_ops::zip_mut_with(
                image.view_mut(),
                (&source_wavefield.view(), &receiver_wavefield.view()),
                |img, (src, rcv)| {
                    let phi = *src * *src;
                    *img = if phi > f64::EPSILON {
                        *src * *rcv / phi
                    } else {
                        0.0
                    };
                },
            )
            .expect("invariant: RTM normalized correlation field shapes asserted equal");
        }

        Ok(())
    }

    /// Apply Laplacian filter for low-wavenumber artifact suppression.
    ///
    /// Replaces the image with its negated discrete Laplacian, `I_f = -Δ_h I`
    /// (Youn & Zhou 2001, via Guitton et al., *Geophysics* **72**(1):S19-S23):
    /// the Laplacian is a high-pass operator (gain ≈ +|k|², DC gain exactly
    /// 0), so smooth backscatter artifacts are suppressed while reflectors
    /// survive. Unlike the previous `I + 0.1·Δ_h I` form there is no
    /// dimensional weight: `-Δ_h I` converges to the physical Laplacian
    /// `-ΔI` under refinement, so the same physical field sampled at `dx` and
    /// `dx/2` filters to the same values up to the `O(h²)` stencil truncation.
    ///
    /// Faces use a second-order one-sided second-derivative stencil
    /// (2*f0 - 5*f1 + 4*f2 - f3) / h^2 (needs n >= 4 on that axis,
    /// zero face contribution when n < 4), and singleton axes
    /// (`n == 1`) contribute zero along that axis while the remaining
    /// axes still filter, so every sample is filtered, including faces and
    /// 2-D (`ny == 1`) grids. A constant image filters to exactly zero.
    /// axes still filter — so every sample is filtered, including faces and
    /// 2-D (`ny == 1`) grids. A constant image filters to exactly zero.
    ///
    /// Output units are image/m²; the DC component is removed by construction.
    fn apply_laplacian_filter(image: &mut Array3<f64>, grid: &Grid) {
        let [nx, ny, nz] = image.shape();
        let mut filtered = Array3::zeros((nx, ny, nz));

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    filtered[[i, j, k]] = -Self::compute_laplacian_3d(image, i, j, k, grid);
                }
            }
        }

        *image = filtered;
    }

    /// Compute 3D Laplacian at grid point (i,j,k).
    ///
    /// Interior: second-order central differences. Faces: second-order
    /// one-sided second-derivative stencil (2*f0 - 5*f1 + 4*f2 - f3) / h^2,
    /// exact on linear and quadratic fields so faces stay grid-independent.
    /// Axes with n == 1 contribute exactly zero; face stencils need n >= 4
    /// and contribute zero when n < 4. A constant field yields exactly zero
    /// everywhere.
    #[must_use]
    fn compute_laplacian_3d(field: &Array3<f64>, i: usize, j: usize, k: usize, grid: &Grid) -> f64 {
        let [nx, ny, nz] = field.shape();
        let centre = field[[i, j, k]];
        let d2_dx2 = if nx <= 1 {
            0.0
        } else if i == 0 {
            if nx < 4 {
                0.0
            } else {
                (2.0 * field[[0, j, k]] - 5.0 * field[[1, j, k]] + 4.0 * field[[2, j, k]]
                    - field[[3, j, k]])
                    / (grid.dx * grid.dx)
            }
        } else if i + 1 >= nx {
            if nx < 4 {
                0.0
            } else {
                (2.0 * field[[nx - 1, j, k]] - 5.0 * field[[nx - 2, j, k]]
                    + 4.0 * field[[nx - 3, j, k]]
                    - field[[nx - 4, j, k]])
                    / (grid.dx * grid.dx)
            }
        } else {
            (field[[i + 1, j, k]] + field[[i - 1, j, k]] - 2.0 * centre) / (grid.dx * grid.dx)
        };
        let d2_dy2 = if ny <= 1 {
            0.0
        } else if j == 0 {
            if ny < 4 {
                0.0
            } else {
                (2.0 * field[[i, 0, k]] - 5.0 * field[[i, 1, k]] + 4.0 * field[[i, 2, k]]
                    - field[[i, 3, k]])
                    / (grid.dy * grid.dy)
            }
        } else if j + 1 >= ny {
            if ny < 4 {
                0.0
            } else {
                (2.0 * field[[i, ny - 1, k]] - 5.0 * field[[i, ny - 2, k]]
                    + 4.0 * field[[i, ny - 3, k]]
                    - field[[i, ny - 4, k]])
                    / (grid.dy * grid.dy)
            }
        } else {
            (field[[i, j + 1, k]] + field[[i, j - 1, k]] - 2.0 * centre) / (grid.dy * grid.dy)
        };
        let d2_dz2 = if nz <= 1 {
            0.0
        } else if k == 0 {
            if nz < 4 {
                0.0
            } else {
                (2.0 * field[[i, j, 0]] - 5.0 * field[[i, j, 1]] + 4.0 * field[[i, j, 2]]
                    - field[[i, j, 3]])
                    / (grid.dz * grid.dz)
            }
        } else if k + 1 >= nz {
            if nz < 4 {
                0.0
            } else {
                (2.0 * field[[i, j, nz - 1]] - 5.0 * field[[i, j, nz - 2]]
                    + 4.0 * field[[i, j, nz - 3]]
                    - field[[i, j, nz - 4]])
                    / (grid.dz * grid.dz)
            }
        } else {
            (field[[i, j, k + 1]] + field[[i, j, k - 1]] - 2.0 * centre) / (grid.dz * grid.dz)
        };

        d2_dx2 + d2_dy2 + d2_dz2
    }
}

impl Default for RtmProcessor {
    fn default() -> Self {
        Self::new(RtmSettings::default())
    }
}

#[cfg(test)]
mod tests;
