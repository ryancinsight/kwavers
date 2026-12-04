//! Westervelt nonlinear pressure correction and history rotation.
//!
//! ## References
//!
//! - Westervelt, P. J. (1963). J. Acoust. Soc. Am. 35(4), 535–537.
//! - Hamilton, M. F. & Blackstock, D. T. (1998). Nonlinear Acoustics, Ch. 3.
//! - Aanonsen, S. I. et al. (1984). J. Acoust. Soc. Am. 75(3), 749–768.

use leto::Array3;

use super::super::solver::FdtdSolver;

impl FdtdSolver {
    /// Apply Westervelt nonlinear correction to the current pressure field.
    ///
    /// First-order pressure–velocity form (consistent with the `p −= Δt·ρc²·∇·u`
    /// update in [`super::update::update_pressure_cpu`]):
    /// ```text
    /// ∂p/∂t = −ρc²∇·u + (β/(ρ₀c₀²)) · ∂(p²)/∂t  [Pa/s]
    /// Δpⁿ    = (β/(ρ₀c₀²)) · ((p*)² − (pⁿ)²)      [Pa]
    /// ```
    /// where `p*` is the pressure after the linear update and `pⁿ` is the
    /// previous step (`p_prev`). The second-order leapfrog source
    /// `Δt²·(β/ρc²)·∂²(p²)/∂t²` belongs in a `p^{n+1} = 2pⁿ − p^{n−1} + …`
    /// recursion; adding it here makes the effect O(Δt) (Hamilton &
    /// Blackstock 1998, Ch. 3; Westervelt 1963).
    /// Note: nl_coeff = β/(ρ₀c₀²).
    pub(crate) fn apply_westervelt_nonlinear_correction(&mut self, _dt: f64) {
        let (Some(nl_coeff), Some(ref mut nl_scratch), Some(p_prev)) = (
            self.nl_coeff.as_ref(),
            self.nl_scratch.as_mut(),
            self.p_prev.as_ref(),
        ) else {
            return;
        };

        for ((&p, &pp), (&nlc, nl)) in self
            .fields
            .p
            .iter()
            .zip(p_prev.iter())
            .zip(nl_coeff.iter().zip(nl_scratch.iter_mut()))
        {
            *nl = nlc * (p * p - pp * pp);
        }

        super::add_nonlinear_pressure_delta(&mut self.fields.p, nl_scratch);
    }

    /// Rotate pressure history: p^{n-2} ← p^{n-1} ← p^n (swap to avoid allocation).
    pub(crate) fn rotate_pressure_history(&mut self) {
        if let Some(ref mut p_prev2) = self.p_prev2 {
            if let Some(ref mut p_prev) = self.p_prev {
                std::mem::swap(p_prev2, p_prev);
            }
        } else if self.p_prev.is_some() {
            self.p_prev2 = self.p_prev.take();
            let [nx, ny, nz] = self.fields.p.shape();
            self.p_prev = Some(Array3::zeros((nx, ny, nz)));
        }

        if let Some(ref mut p_prev) = self.p_prev {
            for (dst, src) in p_prev.iter_mut().zip(self.fields.p.iter()) {
                *dst = *src;
            }
        }
    }
}
