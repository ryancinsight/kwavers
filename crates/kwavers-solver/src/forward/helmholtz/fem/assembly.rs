//! FEM Matrix Assembly for Helmholtz Elements
//!
//! Handles the assembly of global stiffness and mass matrices from element contributions.
//! Provides efficient sparse matrix construction and boundary condition application.

use kwavers_boundary::fem::boundary_mass::add_nodal_boundary_mass;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use kwavers_mesh::Tetrahedron;
use leto::Array1;

/// FEM matrix assembly utilities
#[derive(Debug)]
pub struct FemAssembly {
    // Assembly configuration and optimization parameters
}

impl FemAssembly {
    /// Create new assembly helper
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }

    /// Estimate sparsity pattern for efficient memory allocation
    #[must_use]
    pub fn estimate_sparsity_pattern(&self, num_nodes: usize, _elements: &[Tetrahedron]) -> usize {
        // Estimate number of non-zeros based on tetrahedral connectivity
        // Each node connects to ~20-30 other nodes in 3D tetrahedral mesh

        let avg_connections_per_node = 25; // Conservative estimate
        num_nodes * avg_connections_per_node
    }

    /// Pre-allocate sparse matrices with estimated sparsity
    #[must_use]
    pub fn preallocate_matrices(
        &self,
        num_nodes: usize,
        elements: &[Tetrahedron],
    ) -> (
        CompressedSparseRowMatrix<Complex64>,
        CompressedSparseRowMatrix<Complex64>,
    ) {
        let estimated_nnz = self.estimate_sparsity_pattern(num_nodes, elements);

        let stiffness =
            CompressedSparseRowMatrix::with_capacity(num_nodes, num_nodes, estimated_nnz);
        let mass = CompressedSparseRowMatrix::with_capacity(num_nodes, num_nodes, estimated_nnz);

        (stiffness, mass)
    }

    /// Assemble global matrices from element contributions.
    ///
    /// Builds the element-connectivity pattern once
    /// ([`CompressedSparseRowMatrix::from_element_pattern`]) and adds each
    /// `4 × 4` stiffness and mass block in place, so K and M come out
    /// sorted, coalesced and on one shared pattern (explicit zeros kept) and
    /// `K − k²M` is an in-place `O(nnz)` update. This replaces a per-entry
    /// `add_value` insertion, `O(nnz)` each and `O(nnz²)` overall.
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] when the element arrays
    ///   disagree in length or an element matrix is not `4 × 4`.
    ///
    pub fn assemble_global_matrices_parallel(
        &self,
        elements: &[Tetrahedron],
        element_stiffness: &[leto::Array2<Complex64>],
        element_mass: &[leto::Array2<Complex64>],
        element_rhs: &[Array1<Complex64>],
    ) -> KwaversResult<(
        CompressedSparseRowMatrix<Complex64>,
        CompressedSparseRowMatrix<Complex64>,
        Array1<Complex64>,
    )> {
        Self::validate_element_array_lengths(
            elements,
            element_stiffness,
            element_mass,
            element_rhs,
        )?;
        let num_nodes = Self::find_max_node_index(elements) + 1;
        let invalid =
            |reason: String| KwaversError::InvalidInput(format!("FEM assembly: {reason}"));
        let connectivity: Vec<[usize; 4]> = elements.iter().map(|e| e.nodes).collect();
        let mut global_stiffness =
            CompressedSparseRowMatrix::from_element_pattern(num_nodes, &connectivity)
                .map_err(invalid)?;
        let mut global_mass = global_stiffness.clone();
        let mut global_rhs = Array1::<Complex64>::from_elem(num_nodes, Complex64::default());

        for (index, nodes) in connectivity.iter().enumerate() {
            let (stiffness, mass, rhs) = (
                &element_stiffness[index],
                &element_mass[index],
                &element_rhs[index],
            );
            if stiffness.shape() != [4, 4] || mass.shape() != [4, 4] || rhs.len() != 4 {
                return Err(invalid(format!(
                    "element {index} needs 4x4 stiffness and mass and 4 loads, got {:?}, {:?}, {}",
                    stiffness.shape(),
                    mass.shape(),
                    rhs.len()
                )));
            }
            global_stiffness
                .add_element_block(nodes, |i, j| stiffness[[i, j]])
                .map_err(invalid)?;
            global_mass
                .add_element_block(nodes, |i, j| mass[[i, j]])
                .map_err(invalid)?;
            for (&node, &load) in nodes.iter().zip(rhs.iter()) {
                global_rhs[node] += load;
            }
        }

        Ok((global_stiffness, global_mass, global_rhs))
    }

    fn validate_element_array_lengths(
        elements: &[Tetrahedron],
        element_stiffness: &[leto::Array2<Complex64>],
        element_mass: &[leto::Array2<Complex64>],
        element_rhs: &[Array1<Complex64>],
    ) -> KwaversResult<()> {
        let expected = elements.len();
        let actual = (
            (element_stiffness.len()),
            (element_mass.len()),
            (element_rhs.len()),
        );
        if actual != (expected, expected, expected) {
            return Err(KwaversError::InvalidInput(format!(
                "FEM element contribution length mismatch: elements={expected}, stiffness={}, mass={}, rhs={}",
                actual.0, actual.1, actual.2
            )));
        }

        Ok(())
    }

    /// Apply Dirichlet boundary conditions
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn apply_dirichlet_bc(
        &self,
        stiffness: &mut CompressedSparseRowMatrix<Complex64>,
        mass: &mut CompressedSparseRowMatrix<Complex64>,
        rhs: &mut Array1<Complex64>,
        dirichlet_nodes: &[(usize, Complex64)],
    ) -> KwaversResult<()> {
        for &(node_idx, bc_value) in dirichlet_nodes {
            // Set diagonal entry to 1
            stiffness.set_diagonal(node_idx, Complex64::new(1.0, 0.0));
            mass.set_diagonal(node_idx, Complex64::new(0.0, 0.0));

            // Zero out row and column (except diagonal)
            stiffness.zero_row_off_diagonals(node_idx);
            mass.zero_row_off_diagonals(node_idx);

            // Set RHS to boundary value
            rhs[node_idx] = bc_value;
        }

        Ok(())
    }

    /// Apply Neumann boundary conditions
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn apply_neumann_bc(
        &self,
        rhs: &mut Array1<Complex64>,
        neumann_faces: &[(usize, usize, usize, Complex64)], // (node1, node2, node3, flux_value)
        face_areas: &[f64],
    ) -> KwaversResult<()> {
        for (face_idx, &(n1, n2, n3, flux)) in neumann_faces.iter().enumerate() {
            let area = face_areas.get(face_idx).copied().unwrap_or(1.0);

            // Distribute flux equally among face nodes
            let flux_per_node = flux * area / 3.0;

            rhs[n1] += flux_per_node;
            rhs[n2] += flux_per_node;
            rhs[n3] += flux_per_node;
        }

        Ok(())
    }

    /// Apply lumped first-order Sommerfeld conditions `∂u/∂n − iku = 0`:
    /// `A_ii += −ik w_i` for `(node, w_i)` with boundary weight
    /// `w_i = ∫_Γ φ_i dS`.
    ///
    /// Delegates to [`kwavers_boundary::fem::boundary_mass::add_nodal_boundary_mass`],
    /// which accumulates (inserting a missing diagonal) instead of the old
    /// read–modify–write that skipped nodes without a stored diagonal
    /// (kwavers #1923). Surface-integral (consistent) radiation is
    /// [`kwavers_boundary::FemBoundaryManager::add_radiation_surface`].
    /// # Errors
    /// - Returns a validation error for a node outside the system or a
    ///   non-finite wavenumber or weight.
    ///
    pub fn apply_radiation_bc(
        &self,
        stiffness: &mut CompressedSparseRowMatrix<Complex64>,
        wavenumber: f64,
        radiation_nodes: &[(usize, f64)],
    ) -> KwaversResult<()> {
        add_nodal_boundary_mass(stiffness, radiation_nodes, Complex64::new(0.0, -wavenumber))
    }

    /// Find maximum node index in mesh
    fn find_max_node_index(elements: &[Tetrahedron]) -> usize {
        elements
            .iter()
            .flat_map(|elem| elem.nodes.iter())
            .max()
            .copied()
            .unwrap_or(0)
    }

    /// Optimize matrix storage by removing explicit zeros
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compress_matrices(
        &self,
        stiffness: &mut CompressedSparseRowMatrix<Complex64>,
        mass: &mut CompressedSparseRowMatrix<Complex64>,
    ) -> KwaversResult<()> {
        *stiffness = stiffness.compress();
        *mass = mass.compress();

        Ok(())
    }
}

impl Default for FemAssembly {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leto::Array2;

    fn unit_tetrahedron() -> Tetrahedron {
        Tetrahedron {
            nodes: [0, 1, 2, 3],
            material_id: 0,
            volume: 1.0,
            quality: 1.0,
        }
    }

    #[test]
    fn assembly_rejects_mismatched_element_contribution_lengths() {
        let assembler = FemAssembly::new();
        let elements = [unit_tetrahedron()];
        let stiffness: [Array2<Complex64>; 0] = [];
        let mass = [Array2::zeros((4, 4))];
        let rhs = [Array1::zeros(4)];

        let error = assembler
            .assemble_global_matrices_parallel(&elements, &stiffness, &mass, &rhs)
            .expect_err("mismatched element contributions must be rejected");

        match error {
            KwaversError::InvalidInput(message) => {
                assert!(message.contains("elements=1"));
                assert!(message.contains("stiffness=0"));
                assert!(message.contains("mass=1"));
                assert!(message.contains("rhs=1"));
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }
}
