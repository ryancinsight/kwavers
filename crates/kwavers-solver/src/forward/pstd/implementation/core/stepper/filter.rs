//! Anti-aliasing spectral filter for `PSTDSolver`.

use super::super::orchestrator::PSTDSolver;
use super::ops::filter_real_field_in_place;
use kwavers_core::error::KwaversResult;

impl PSTDSolver {
    /// Apply anti-aliasing filter to field variables.
    ///
    /// Removes high-frequency spatial components that can cause instability
    /// or aliasing when using PSTD with nonlinearities.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(crate) fn apply_anti_aliasing_filter(&mut self) -> KwaversResult<()> {
        if let Some(filter) = &self.filter {
            // filter has shape (nx, ny, nz_c) — truncated to the r2c half-spectrum
            // in construction. All k-space buffers (p_k, ux_k, …) are (nx, ny, nz_c).
            // R2C forward: real field (nx,ny,nz) → half-spectrum (nx,ny,nz_c).
            // C2R inverse: half-spectrum → real field (nx,ny,nz), consuming the half-spectrum.

            // Pressure and the split density components use p_k as the
            // transform buffer; the velocity components use ux_k.
            for field in [
                &mut self.fields.p,
                &mut self.rhox,
                &mut self.rhoy,
                &mut self.rhoz,
            ] {
                filter_real_field_in_place(&self.fft, &mut self.p_k, filter, field);
            }
            for field in [
                &mut self.fields.ux,
                &mut self.fields.uy,
                &mut self.fields.uz,
            ] {
                filter_real_field_in_place(&self.fft, &mut self.ux_k, filter, field);
            }
        }
        Ok(())
    }
}
