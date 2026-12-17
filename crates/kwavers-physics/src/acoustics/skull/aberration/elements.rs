//! Phase correction extraction for planar array elements.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_medium::continuous_to_discrete;
use leto::{Array1, Array3};

use super::model::AberrationCorrection;
use kwavers_core::constants::numerical::TWO_PI;

impl AberrationCorrection<'_> {
    /// Compute scalar phase correction for each element of a 2D planar array.
    ///
    /// For element `l` at aperture position `(x_m, y_m)`,
    /// `phi_corr,l = -sum_z [k_skull(i,j,z) - k_water] dz`, where `(i,j)` is
    /// the nearest grid cell to the element's world position, measured from
    /// the grid origin.
    /// # Errors
    /// - Returns [`KwaversError::DimensionMismatch`] if the precondition for mismatched array or grid dimensions is violated.
    ///
    pub fn compute_element_corrections(
        &self,
        frequency: f64,
        element_x_m: &[f64],
        element_y_m: &[f64],
    ) -> KwaversResult<Array1<f64>> {
        if element_x_m.len() != element_y_m.len() {
            return Err(KwaversError::DimensionMismatch(format!(
                "element_x_m has length {}, element_y_m has length {}",
                element_x_m.len(),
                element_y_m.len()
            )));
        }

        let nz = self.grid.nz;
        let k_water = TWO_PI * frequency / self.c_water;
        let dz = self.grid.dz;
        let mut corrections = Array1::zeros([element_x_m.len()]);

        for (elem_idx, (&xm, &ym)) in element_x_m.iter().zip(element_y_m.iter()).enumerate() {
            let (i, j) = self.element_column(xm, ym);

            let mut total_phase = 0.0_f64;
            for k in 0..nz {
                let c_local = self.skull.sound_speed[[i, j, k]];
                if c_local > 0.0 {
                    let k_local = TWO_PI * frequency / c_local;
                    total_phase += (k_local - k_water) * dz;
                }
            }
            corrections[elem_idx] = -total_phase;
        }

        Ok(corrections)
    }

    /// Compute element phase corrections from a precomputed phase map.
    ///
    /// The correction for element `l` is `-phases[gi, gj, Nz-1]`, where
    /// `(gi,gj)` is the nearest grid cell to the element position.
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    #[must_use]
    pub fn element_corrections_from_map(
        &self,
        phases: &Array3<f64>,
        element_x_m: &[f64],
        element_y_m: &[f64],
    ) -> Array1<f64> {
        debug_assert_eq!(element_x_m.len(), element_y_m.len());
        let nz = self.grid.nz;
        let mut corr = Array1::zeros([element_x_m.len().min(element_y_m.len())]);
        for (idx, (&xm, &ym)) in element_x_m.iter().zip(element_y_m.iter()).enumerate() {
            let (i, j) = self.element_column(xm, ym);
            corr[idx] = -phases[[i, j, nz - 1]];
        }
        corr
    }

    /// Nearest grid column `(i, j)` to the element at world position
    /// `(x_m, y_m)`, clamped to the grid.
    ///
    /// Positions are measured from the grid origin through the shared
    /// origin-aware nearest-sample lookup, not as `x / dx` (kwavers#1729).
    fn element_column(&self, x_m: f64, y_m: f64) -> (usize, usize) {
        let (i, j, _) = continuous_to_discrete(x_m, y_m, self.grid.origin[2], self.grid);
        (i, j)
    }
}
