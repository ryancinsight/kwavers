use super::super::source_injection;
use super::PSTDSolver;
use crate::forward::pstd::config::KSpaceMethod;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_source::Source;
use std::sync::Arc;

impl PSTDSolver {
    /// Add source arc.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(crate) fn add_source_arc(&mut self, source: Arc<dyn Source>) -> KwaversResult<()> {
        if self.config.kspace_method == KSpaceMethod::KSpaceSecondOrder {
            return Err(KwaversError::FeatureNotAvailable(
                "KSpaceSecondOrder does not support time-varying sources; select KSpaceFirstOrder"
                    .to_owned(),
            ));
        }
        let mask_leto = source.create_mask(&self.grid);
        let mask = clone_mask(&mask_leto);
        let mode = source_injection::determine_injection_mode(&mask);

        self.dynamic_sources.push((source, mask));
        self.source_injection_modes.push(mode);
        Ok(())
    }
}

fn clone_mask(mask: &leto::Array3<f64>) -> leto::Array3<f64> {
    let [nx, ny, nz] = mask.shape();
    leto::Array3::from_shape_vec([nx, ny, nz], mask.iter().copied().collect())
        .expect("PSTD source mask shape must match contiguous ndarray storage")
}
