//! Westervelt nonlinear pressure correction using a pre-update pressure snapshot.
//!
//! ## References
//!
//! - Westervelt, P. J. (1963). J. Acoust. Soc. Am. 35(4), 535–537.
//! - Hamilton, M. F. & Blackstock, D. T. (1998). Nonlinear Acoustics, Ch. 3.
//! - Aanonsen, S. I. et al. (1984). J. Acoust. Soc. Am. 75(3), 749–768.

use super::super::solver::FdtdSolver;

impl FdtdSolver {
    /// Snapshot the pressure for this sub-step, including initial and imposed pressure.
    pub(super) fn snapshot_pressure_before_update(&mut self) {
        if let Some(previous) = &mut self.p_prev {
            for (dst, &src) in previous.iter_mut().zip(self.fields.p.iter()) {
                *dst = src;
            }
        }
    }

    /// Correct the first-order pressure–velocity update for weak nonlinearity.
    ///
    /// The pressure-rate equation contains `(β/(ρ₀c₀²)) · ∂(p²)/∂t`.
    /// Over a sub-step, approximate this increment with the pressure before
    /// the update and the provisional pressure from the linear update.
    pub(super) fn apply_westervelt_nonlinear_correction(&mut self) {
        let (Some(nl_coeff), Some(nl_scratch), Some(previous)) = (
            self.nl_coeff.as_ref(),
            self.nl_scratch.as_mut(),
            self.p_prev.as_ref(),
        ) else {
            return;
        };

        for (((&pressure, &previous), &coeff), delta) in self
            .fields
            .p
            .iter()
            .zip(previous.iter())
            .zip(nl_coeff.iter())
            .zip(nl_scratch.iter_mut())
        {
            // Factor the difference of squares to retain small pressure changes.
            *delta = coeff * (pressure - previous) * (pressure + previous);
        }

        super::add_nonlinear_pressure_delta(&mut self.fields.p, nl_scratch);
    }
}
