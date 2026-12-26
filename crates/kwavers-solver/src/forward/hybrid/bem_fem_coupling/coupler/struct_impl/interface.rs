//! FEM/BEM interface data transfer — extraction and relaxed application.

use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;

use super::BemFemCoupler;

impl BemFemCoupler {
    /// Extract FEM field values at the coupling interface nodes.
    ///
    /// # Errors
    /// Returns `Err` when an interface node index exceeds the field length.
    pub(super) fn extract_fem_interface(
        &self,
        fem_field: &[Complex64],
    ) -> KwaversResult<Vec<Complex64>> {
        let mut interface_values = Vec::new();
        for &node_idx in &self.interface.fem_interface_nodes {
            let value = fem_field.get(node_idx).ok_or_else(|| {
                kwavers_core::error::KwaversError::InvalidInput(format!(
                    "FEM interface node index {} is out of bounds (fem_field len {})",
                    node_idx,
                    (fem_field.len())
                ))
            })?;
            interface_values.push(*value);
        }
        Ok(interface_values)
    }

    /// Apply FEM interface values to the BEM boundary with relaxation.
    ///
    /// For each FEM interface node, the corresponding BEM element value is
    /// updated as `α · fem + (1 − α) · current` where `α` is
    /// `config.relaxation_factor`.
    ///
    /// # Errors
    /// Always returns `Ok`; signature matches the error-propagation chain.
    pub(super) fn apply_to_bem_boundary(
        &self,
        fem_values: &[Complex64],
        bem_boundary_values: &mut [Complex64],
    ) -> KwaversResult<()> {
        for (i, &fem_value) in fem_values.iter().enumerate() {
            if i < (self.interface.fem_interface_nodes.len()) {
                let fem_node_idx = self.interface.fem_interface_nodes[i];
                if let Some(&bem_element_idx) =
                    self.interface.node_element_mapping.get(&fem_node_idx)
                {
                    if bem_element_idx < (bem_boundary_values.len()) {
                        let current_value = bem_boundary_values[bem_element_idx];
                        bem_boundary_values[bem_element_idx] = self.config.relaxation_factor
                            * fem_value
                            + (1.0 - self.config.relaxation_factor) * current_value;
                    }
                }
            }
        }
        Ok(())
    }
}
