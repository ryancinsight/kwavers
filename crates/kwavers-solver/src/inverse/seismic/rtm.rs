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
mod tests {
    use super::*;
    use kwavers_grid::Grid;
    use leto::Array3;

    /// Zero-lag imaging condition: I(x) = S(x)·R(x).
    ///
    /// For S=1, R=1: I = 1.  Image shape must match grid dimensions.
    #[test]
    fn zero_lag_unit_fields_produces_unit_image() {
        let grid = Grid::new(10, 10, 10, 1e-3, 1e-3, 1e-3).unwrap();
        // Imaging-condition scope only: the Laplacian filter is covered by
        // its own tests below (a correct high-pass maps this uniform image
        // to zero, which would mask the condition under test).
        let processor = RtmProcessor::new(RtmSettings {
            imaging_condition: ImagingCondition::ZeroLag,
            apply_laplacian: false,
            ..RtmSettings::default()
        });

        let source_field = Array3::ones((10, 10, 10));
        let receiver_field = Array3::ones((10, 10, 10));

        let image = processor
            .migrate(&source_field, &receiver_field, &grid)
            .unwrap();

        assert_eq!(image.shape(), [10, 10, 10]);
        // I(x) = 1·1 = 1 everywhere.
        assert!(
            image.iter().all(|&v| (v - 1.0).abs() < f64::EPSILON),
            "centre = {}",
            image[[5, 5, 5]]
        );
    }

    /// Normalized (source-illumination-compensated) imaging condition.
    ///
    /// Formula: I_norm(x) = S(x)·R(x) / (S²(x) + ε)
    ///
    /// Test case:
    ///   S = 3.0, R = 6.0  →  I_norm = 3·6 / 9 = 18/9 = 2.0
    ///
    /// Verifies amplitude is preserved (not collapsed to ±1 as incorrect NCC
    /// would produce) and that the illumination compensation correctly removes
    /// the source amplitude envelope.
    #[test]
    fn normalized_condition_gives_illumination_compensated_reflectivity() {
        let settings = RtmSettings {
            imaging_condition: ImagingCondition::Normalized,
            apply_laplacian: false,
            ..RtmSettings::default()
        };
        let processor = RtmProcessor::new(settings);
        let grid = Grid::new(5, 5, 5, 1e-3, 1e-3, 1e-3).unwrap();

        let source_field = Array3::from_elem([5, 5, 5], 3.0_f64);
        let receiver_field = Array3::from_elem([5, 5, 5], 6.0_f64);

        let image = processor
            .migrate(&source_field, &receiver_field, &grid)
            .unwrap();

        // I_norm = 3*6 / (3*3) = 18/9 = 2.0 exactly (phi = 9 >> f64::EPSILON)
        assert!(
            image.iter().all(|&v| (v - 2.0).abs() < 1e-12),
            "expected 2.0 everywhere, centre = {}",
            image[[2, 2, 2]]
        );
    }

    /// 2nd-order Laplacian at interior point with unit spacing.
    ///
    /// Field: centre = 6, each of 6 face-neighbours = 1.
    /// Expected per axis: (1 + 1 − 2·6) / 1² = −10.
    /// Total: −30.
    #[test]
    fn laplacian_3d_stencil_matches_analytical_value() {
        let grid = Grid::new(5, 5, 5, 1.0, 1.0, 1.0).unwrap();

        let mut field = Array3::zeros((5, 5, 5));
        field[[2, 2, 2]] = 6.0;
        field[[1, 2, 2]] = 1.0;
        field[[3, 2, 2]] = 1.0;
        field[[2, 1, 2]] = 1.0;
        field[[2, 3, 2]] = 1.0;
        field[[2, 2, 1]] = 1.0;
        field[[2, 2, 3]] = 1.0;

        let lap = RtmProcessor::compute_laplacian_3d(&field, 2, 2, 2, &grid);
        // (1+1−12) + (1+1−12) + (1+1−12) = −10 − 10 − 10 = −30
        assert!((lap + 30.0).abs() < f64::EPSILON);
    }

    /// Constant image filters to exactly zero everywhere (DC gain 0).
    ///
    /// Pallas oracle criterion 1. The old `I + 0.1·ΔI` form passed DC with
    /// gain 1; the corrected `-ΔI` high-pass removes it. Faces included:
    /// every sample must be zero, not just the interior.
    #[test]
    fn laplacian_filter_constant_image_gives_zero_everywhere() {
        let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
        let processor = RtmProcessor::default(); // apply_laplacian: true

        let source_field = Array3::ones((8, 8, 8));
        let receiver_field = Array3::ones((8, 8, 8));

        let image = processor
            .migrate(&source_field, &receiver_field, &grid)
            .unwrap();

        assert!(
            image.iter().all(|&v| v == 0.0),
            "DC must vanish everywhere, max |v| = {}",
            image.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
        );
    }

    /// Same physical quadratic field at two spacings filters identically.
    ///
    /// Pallas oracle criterion 3 (grid independence). For `f = x²` the
    /// central second difference is exact, so the interior filtered value
    /// must be `-2` at both `dx = 1` and `dx = 0.5` over the same `[0, 8]` m
    /// extent. The old dimensional `0.1` weight scaled as `1/dx²`.
    #[test]
    fn laplacian_filter_quadratic_matches_at_two_spacings() {
        for (n, dx) in [(9_usize, 1.0_f64), (17_usize, 0.5_f64)] {
            let grid = Grid::new(n, 3, 3, dx, dx, dx).unwrap();
            let mut field = Array3::zeros((n, 3, 3));
            for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
                let x = i as f64 * dx;
                *v = x * x;
                let _ = (j, k);
            }

            let mut image = field;
            RtmProcessor::apply_laplacian_filter(&mut image, &grid);

            // Interior: -d²x²/dx² = -2 exactly (FD exact on quadratics).
            assert!(
                (image[[n / 2, 1, 1]] + 2.0).abs() < 1e-12,
                "dx = {dx}: interior = {}, want -2",
                image[[n / 2, 1, 1]]
            );
        }
    }

    /// High-pass response: smooth content suppressed, Nyquist amplified.
    ///
    /// Pallas oracle criterion 2. A wide Gaussian (peak 1) must shrink well
    /// below its input amplitude, while a ±1 checkerboard (Nyquist mode)
    /// must grow far above it. The old form did the reverse at mm spacing
    /// (gain −1.2e6, sign-flipped) and ~nothing at 10 m (gain 0.988).
    #[test]
    fn laplacian_filter_suppresses_smooth_amplifies_nyquist() {
        let grid = Grid::new(16, 16, 16, 1.0, 1.0, 1.0).unwrap();

        let mut smooth = Array3::zeros((16, 16, 16));
        for ([i, j, k], v) in smooth.indexed_iter_mut().expect("contiguous test field") {
            let r2 = (i as f64 - 7.5).powi(2) + (j as f64 - 7.5).powi(2) + (k as f64 - 7.5).powi(2);
            *v = (-r2 / (2.0 * 3.0_f64.powi(2))).exp();
        }
        RtmProcessor::apply_laplacian_filter(&mut smooth, &grid);
        let smooth_centre = smooth[[7, 7, 7]].abs();
        assert!(
            smooth_centre < 0.5,
            "smooth Gaussian peak 1 must be suppressed, got {smooth_centre}"
        );

        let mut checker = Array3::zeros((16, 16, 16));
        for ([i, j, k], v) in checker.indexed_iter_mut().expect("contiguous test field") {
            *v = if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 };
        }
        RtmProcessor::apply_laplacian_filter(&mut checker, &grid);
        let checker_max = checker.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        assert!(
            checker_max > 10.0,
            "Nyquist checkerboard must be amplified, got {checker_max}"
        );
    }

    /// Faces are filtered and singleton axes still propagate the filter.
    ///
    /// Pallas oracle criterion 4. On an `(8, 1, 8)` grid with an
    /// x-quadratic field the output must differ from the input (the old
    /// empty `1..ny-1` loop was a bit-identical no-op): interior `-2`,
    /// one-sided face `-2`, and zero contribution from the singleton
    /// y axis (no panic, no NaN).
    #[test]
    fn laplacian_filter_covers_faces_and_singleton_axis() {
        let grid = Grid::new(8, 1, 8, 1.0, 1.0, 1.0).unwrap();
        let mut field = Array3::zeros((8, 1, 8));
        for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
            *v = (i as f64).powi(2);
            let _ = (j, k);
        }
        let input = field.clone();

        RtmProcessor::apply_laplacian_filter(&mut field, &grid);

        assert!(
            field.iter().zip(input.iter()).any(|(&a, &b)| a != b),
            "ny = 1 grid must be filtered, not a no-op"
        );
        assert!(
            (field[[4, 0, 4]] + 2.0).abs() < 1e-12,
            "interior = {}, want -2",
            field[[4, 0, 4]]
        );
        assert!(
            (field[[0, 0, 4]] + 2.0).abs() < 1e-12,
            "one-sided face = {}, want -2",
            field[[0, 0, 4]]
        );
        assert!(
            field.iter().all(|v| v.is_finite()),
            "no NaN or infinite samples"
        );
    }

    /// Linear fields filter to zero on faces at every spacing.
    ///
    /// Owner review on #1690: the clamped face reduced to (f1-f0)/h^2, so
    /// f=x gave 1/h on faces and diverged under refinement. The one-sided
    /// second-derivative face is exact on linears: face and interior are 0
    /// at both dx = 1 and dx = 0.5 over the same extent.
    #[test]
    fn laplacian_filter_linear_field_zero_on_faces_at_two_spacings() {
        for (n, dx) in [(9_usize, 1.0_f64), (17_usize, 0.5_f64)] {
            let grid = Grid::new(n, 3, 3, dx, dx, dx).unwrap();
            let mut field = Array3::zeros((n, 3, 3));
            for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
                *v = i as f64 * dx;
                let _ = (j, k);
            }
            RtmProcessor::apply_laplacian_filter(&mut field, &grid);
            assert!(
                field[[0, 1, 1]].abs() < 1e-12,
                "dx = {dx}: face = {}, want 0",
                field[[0, 1, 1]]
            );
            assert!(
                field[[n - 1, 1, 1]].abs() < 1e-12,
                "dx = {dx}: far face = {}, want 0",
                field[[n - 1, 1, 1]]
            );
            assert!(
                field[[n / 2, 1, 1]].abs() < 1e-12,
                "dx = {dx}: interior = {}, want 0",
                field[[n / 2, 1, 1]]
            );
        }
    }

    /// Quadratic faces are spacing-independent.
    ///
    /// For f = x^2 the true -Laplacian is -2 everywhere along x (y/z flat).
    /// Both faces must give -2 at dx = 1 and dx = 0.5, matching the interior.
    #[test]
    fn laplacian_filter_quadratic_faces_match_interior_at_two_spacings() {
        for (n, dx) in [(9_usize, 1.0_f64), (17_usize, 0.5_f64)] {
            let grid = Grid::new(n, 3, 3, dx, dx, dx).unwrap();
            let mut field = Array3::zeros((n, 3, 3));
            for ([i, j, k], v) in field.indexed_iter_mut().expect("contiguous test field") {
                let x = i as f64 * dx;
                *v = x * x;
                let _ = (j, k);
            }
            RtmProcessor::apply_laplacian_filter(&mut field, &grid);
            assert!(
                (field[[0, 1, 1]] + 2.0).abs() < 1e-12,
                "dx = {dx}: face = {}, want -2",
                field[[0, 1, 1]]
            );
            assert!(
                (field[[n - 1, 1, 1]] + 2.0).abs() < 1e-12,
                "dx = {dx}: far face = {}, want -2",
                field[[n - 1, 1, 1]]
            );
            assert!(
                (field[[n / 2, 1, 1]] + 2.0).abs() < 1e-12,
                "dx = {dx}: interior = {}, want -2",
                field[[n / 2, 1, 1]]
            );
        }
    }

    /// Narrow axes below the 4-point face width contribute zero on faces.
    ///
    /// Explicit policy for n = 2 and n = 3: no invented values, so a
    /// constant field still filters to exactly zero and nothing diverges.
    #[test]
    fn laplacian_filter_narrow_axes_faces_contribute_zero() {
        for n in [2_usize, 3_usize] {
            let grid = Grid::new(n, n, n, 1.0, 1.0, 1.0).unwrap();
            let field = Array3::ones((n, n, n));
            let mut image = field;
            RtmProcessor::apply_laplacian_filter(&mut image, &grid);
            assert!(
                image.iter().all(|&v| v == 0.0),
                "n = {n}: constant must stay zero, max = {}",
                image.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
            );
        }
    }
}
