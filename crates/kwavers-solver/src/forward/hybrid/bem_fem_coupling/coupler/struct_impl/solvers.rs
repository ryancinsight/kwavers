//! BEM system solve, FEM matrix assembly, and linear solver.

use kwavers_math::fft::Complex64;
use kwavers_math::linear_algebra::sparse::CompressedSparseRowMatrix;
use leto::{Array1, LetoError};
use leto_ops::application::sparse::CooMatrix;

use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_mesh::tetrahedral::TetrahedralMesh;

use super::BemFemCoupler;
use crate::forward::tetrahedron::LinearTetrahedron;
use kwavers_core::constants::numerical::TWO_PI;

impl BemFemCoupler {
    /// Solve the exterior BEM system driven by the FEM interface trace in
    /// `bem_boundary_values` (#1421).
    ///
    /// Interface nodes receive Dirichlet boundary data from
    /// `bem_boundary_values[node]`; any remaining BEM vertices receive the
    /// Sommerfeld radiation condition. The solved surface pressure is written
    /// back by global node index, independent of the caller's listing order.
    ///
    /// # Errors
    /// Propagates errors from `BemSolver::solve`.
    pub(crate) fn solve_bem_system(
        &mut self,
        bem_boundary_values: &mut [Complex64],
        wavenumber: f64,
    ) -> KwaversResult<()> {
        let nv = self.bem_solver.vertices.len();
        if nv == 0 {
            return Ok(());
        }

        let c = self.bem_solver.config.sound_speed;
        self.bem_solver.config.frequency = wavenumber * c / TWO_PI;
        self.bem_solver.config.wavenumber = wavenumber;

        let mut is_interface = vec![false; nv];
        let mut dirichlet_bcs = Vec::with_capacity(self.interface.bem_interface_elements.len());
        for &node in &self.interface.bem_interface_elements {
            if node < nv && !is_interface[node] {
                if let Some(&value) = bem_boundary_values.get(node) {
                    is_interface[node] = true;
                    dirichlet_bcs.push((node, value));
                }
            }
        }
        let radiation_nodes: Vec<usize> = is_interface
            .iter()
            .enumerate()
            .filter_map(|(node, &used)| (!used).then_some(node))
            .collect();

        {
            let bm = self.bem_solver.boundary_manager();
            bm.clear();
            if !dirichlet_bcs.is_empty() {
                bm.add_dirichlet(dirichlet_bcs);
            }
            if !radiation_nodes.is_empty() {
                bm.add_radiation(radiation_nodes);
            }
        }

        let solution = self.bem_solver.solve(wavenumber, None)?;

        for &node in &self.interface.bem_interface_elements {
            if let (Some(value), Ok(&pressure)) = (
                bem_boundary_values.get_mut(node),
                solution.boundary_pressure.get([node]),
            ) {
                *value = pressure;
            }
        }

        Ok(())
    }

    /// Assemble the FEM Helmholtz matrix through Leto's provider-owned COO
    /// assembly and CSR compression.
    ///
    /// Each linear tetrahedron contributes the P1 stiffness and consistent
    /// mass matrices. The provider COO representation is duplicate-tolerant,
    /// so element contributions and interface penalties are accumulated before
    /// conversion to the CSR storage consumed by the complex solver.
    ///
    /// # Errors
    /// Returns a numerical error when an element Jacobian is singular.
    pub(crate) fn assemble_system_matrix(
        &self,
        fem_mesh: &TetrahedralMesh,
        wavenumber: f64,
    ) -> KwaversResult<CompressedSparseRowMatrix<Complex64>> {
        let num_nodes = fem_mesh.nodes.len();
        let mut coo = CooMatrix::new(num_nodes, num_nodes);

        for element in &fem_mesh.elements {
            let n_indices = element.nodes;
            let Some(tet) =
                LinearTetrahedron::new(n_indices.map(|n| fem_mesh.nodes[n].coordinates))
            else {
                return Err(KwaversError::Numerical(NumericalError::SingularMatrix {
                    operation: "element_jacobian".to_owned(),
                    condition_number: 0.0,
                }));
            };

            let (stiffness, mass) = (tet.stiffness(), tet.mass());
            let k_squared = wavenumber * wavenumber;
            for (i, &row) in n_indices.iter().enumerate() {
                for (j, &col) in n_indices.iter().enumerate() {
                    let value = Complex64::from(k_squared.mul_add(-mass[i][j], stiffness[i][j]));
                    coo.push(row, col, value);
                }
            }
        }

        // Penalty enforcement for Dirichlet interface nodes.
        let penalty = 1.0e14;
        for &node_idx in &self.interface.fem_interface_nodes {
            if node_idx < num_nodes {
                coo.push(node_idx, node_idx, Complex64::from(penalty));
            }
        }

        let csr = coo.to_csr();
        let (values, col_indices, row_pointers) = csr.as_parts();
        Ok(CompressedSparseRowMatrix::new(
            num_nodes,
            num_nodes,
            values.to_vec(),
            col_indices.to_vec(),
            row_pointers.to_vec(),
            values.len(),
        ))
    }

    /// Solve the assembled FEM linear system through Leto's complex solver.
    ///
    /// Applies penalty-row Dirichlet boundary conditions for interface nodes
    /// before solving. Overwrites `fem_field` with the solution.
    ///
    /// # Errors
    /// Propagates errors from Leto's provider-owned complex solver.
    pub(crate) fn solve_linear_system(
        &self,
        matrix: &CompressedSparseRowMatrix<Complex64>,
        fem_field: &mut [Complex64],
    ) -> KwaversResult<()> {
        let num_nodes = matrix.rows;
        let penalty = 1.0e14;
        let mut rhs = Array1::<Complex64>::from_elem(num_nodes, Complex64::default());

        for &node_idx in &self.interface.fem_interface_nodes {
            if node_idx < num_nodes {
                let prescribed_val = fem_field[node_idx];
                rhs[node_idx] += Complex64::from(penalty) * prescribed_val;
            }
        }

        let dense_matrix = matrix.to_dense_array()?;
        let solution =
            kwavers_math::complex_solve(&dense_matrix, &rhs).map_err(|error| match error {
                LetoError::NumericalBreakdown(detail) => {
                    KwaversError::Numerical(NumericalError::SolverFailed {
                        method: "complex_solve".to_owned(),
                        reason: detail,
                    })
                }
                other => KwaversError::from(other),
            })?;
        let solution = solution.as_slice().ok_or_else(|| {
            kwavers_core::error::KwaversError::InvalidInput(
                "complex solver returned a non-contiguous solution".to_owned(),
            )
        })?;
        if solution.len() != num_nodes || fem_field.len() < num_nodes {
            return Err(kwavers_core::error::KwaversError::DimensionMismatch(
                "complex FEM solution dimensions do not match the assembled system".to_owned(),
            ));
        }
        fem_field[..num_nodes].copy_from_slice(solution);

        Ok(())
    }
}
