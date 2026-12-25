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
    /// Solve the BEM system via rigid-scattering CFIE for the given `wavenumber`.
    ///
    /// Updates `bem_boundary_values` at interface element indices with the
    /// BEM surface pressure. The BEM vertices are the FEM nodes in node
    /// order, so the pressure of interface node `g` is `p_surface[g]`
    /// whatever order the caller listed the boundary nodes in (#1421).
    ///
    /// # Errors
    /// Propagates errors from `BemSolver::solve_rigid`.
    pub(crate) fn solve_bem_system(
        &mut self,
        bem_boundary_values: &mut [Complex64],
        wavenumber: f64,
    ) -> KwaversResult<()> {
        use crate::forward::bem::field::{compute_vertex_normals, plane_wave_incident};

        let nv = self.bem_solver.vertices.len();
        if nv == 0 {
            return Ok(());
        }

        let c = self.bem_solver.config.sound_speed;
        let f = wavenumber * c / (TWO_PI);
        self.bem_solver.config.frequency = f;
        self.bem_solver.config.wavenumber = wavenumber;
        self.bem_solver.config.coupling = crate::forward::bem::Coupling::Optimal;
        // The rigid system is cached per configuration (wavenumber included),
        // so repeated coupling iterations at one wavenumber reuse it and a new
        // wavenumber reassembles it (kwavers #1910).

        let normals = compute_vertex_normals(&self.bem_solver.vertices, &self.bem_solver.triangles);
        let (p_inc, dp_inc_dn) = plane_wave_incident(
            &self.bem_solver.vertices,
            &normals,
            [1.0, 0.0, 0.0],
            wavenumber,
            kwavers_math::fft::Complex64::new(1.0, 0.0),
        );

        let p_surface = self.bem_solver.solve_rigid(p_inc, dp_inc_dn)?;

        for &node in &self.interface.bem_interface_elements {
            if let (Some(value), Some(&pressure)) =
                (bem_boundary_values.get_mut(node), p_surface.get(node))
            {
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
