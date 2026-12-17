//! Inherent impl methods for [`ReverseTimeMigration`]: top-level entry points.
//!
//! Delegates to focused submodules:
//! - [`propagation`]   – exact source and receiver wavefield time histories
//! - [`wavefield`]     – single finite-difference time step (4th-order FD Laplacian)
//! - [`imaging`]       – apply_imaging_condition (all six k-Wave variants)
//! - [`laplacian`]     – 2nd-order spatial Laplacian and Laplacian filter
//! - [`illumination`]  – source illumination accumulation
//!
//! All triple-nested-for-loop stencils are routed through Moirai-backed
//! strided view passes (see individual submodules).

mod illumination;
mod imaging;
mod laplacian;
mod parallel;
mod propagation;
pub(super) mod tests;
mod wavefield;

use kwavers_core::error::KwaversResult;
use leto::Array3;

use super::types::ReverseTimeMigration;
use parallel::for_each_view_mut;

impl ReverseTimeMigration {
    /// Perform RTM for a single shot gather.
    ///
    /// # Algorithm
    /// 1. Forward propagation, retaining the source pressure at every sample time.
    /// 2. Time-reversed backward propagation of receiver data.
    /// 3. Apply the configured imaging condition.
    /// 4. Accumulate source illumination.
    ///
    /// Reference: Baysal et al. (1983), "Reverse time migration",
    /// *Geophysics* **48**(11), 1514–1524.
    /// # Errors
    /// - Returns `KwaversError::FeatureNotAvailable` if `base_config` fails
    ///   [`crate::reconstruction::ReconstructionConfig::validate`] (kwavers#1695).
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn migrate_shot(
        &mut self,
        shot_data: &leto::Array2<f64>,
        source_position: (usize, usize, usize),
        receiver_positions: &[(usize, usize, usize)],
        grid: &kwavers_grid::Grid,
    ) -> KwaversResult<()> {
        self.config.base_config.validate()?;
        let n_time_steps = shot_data.shape()[1];

        let source_wavefield = self.forward_propagation(source_position, grid, n_time_steps)?;

        let receiver_wavefield =
            self.backward_propagation(shot_data, receiver_positions, grid, n_time_steps)?;

        self.apply_imaging_condition(&source_wavefield, &receiver_wavefield)?;

        self.update_source_illumination(&source_wavefield)?;

        Ok(())
    }

    /// Apply post-processing to the migrated image.
    ///
    /// Normalises by source illumination (`√illumination`) and optionally
    /// applies a mild Laplacian filter to suppress migration artefacts.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn post_process_image(&mut self) -> KwaversResult<()> {
        use super::super::constants::RTM_AMPLITUDE_THRESHOLD;

        let illumination = self.source_illumination.view();
        for_each_view_mut(self.image.view_mut(), |idx, img| {
            let illum = illumination[idx];
            if illum > RTM_AMPLITUDE_THRESHOLD {
                *img /= illum.sqrt();
            }
        });

        if self.config.base_config.filter != crate::reconstruction::ReconstructionFilterType::None {
            let filtered = Self::apply_laplacian_filter_inplace(&self.image.clone())?;
            self.image.assign(&filtered);
        }

        Ok(())
    }

    /// Thin wrapper: calls [`laplacian::apply_laplacian_filter_inplace`].
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn apply_laplacian_filter_inplace(
        image: &Array3<f64>,
    ) -> KwaversResult<Array3<f64>> {
        let laplacian = Self::compute_laplacian(&image.view())?;
        // result = image − 0.1·∇²image, single native pass (leto has no array operators)
        let mut result = Array3::<f64>::zeros(image.shape());
        leto_ops::zip_mut_with(
            result.view_mut(),
            (&image.view(), &laplacian.view()),
            |r, (img, lap)| *r = *img - 0.1_f64 * *lap,
        )
        .expect("invariant: laplacian-filter shapes match image");
        Ok(result)
    }
}
