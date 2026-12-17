//! Linear (trilinear) interpolation for inter-domain coupling.

use super::{InterpolationManager, SourceIndexMap};
use kwavers_core::error::KwaversResult;
use leto::Array3;

impl InterpolationManager {
    /// Trilinear interpolation from source to target grid.
    ///
    /// Delegates the eight-corner stencil to `leto_ops::trilinear_index_space`,
    /// which places the floor index at `min(⌊f⌋, n − 2)` so the last plane is
    /// reproduced exactly (identity transfer is the identity).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn linear_interpolation(
        source_field: &Array3<f64>,
        source_coords: &[(f64, f64, f64)],
        target_coords: &[(f64, f64, f64)],
    ) -> KwaversResult<Array3<f64>> {
        let shape = source_field.shape();
        let mut result = Array3::zeros(shape);

        if source_coords.is_empty() || target_coords.is_empty() {
            return Ok(result);
        }

        let map = SourceIndexMap::new(source_coords, shape);
        let view = source_field.view();
        for (idx, &target) in target_coords.iter().enumerate().take(result.len()) {
            let [fi, fj, fk] = map.fractional_index(target);
            let value = leto_ops::trilinear_index_space(view, fi, fj, fk);
            SourceIndexMap::store(&mut result, idx, value);
        }

        Ok(result)
    }
}
