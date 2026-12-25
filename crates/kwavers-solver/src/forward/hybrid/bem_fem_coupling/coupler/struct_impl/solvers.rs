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
    /// Solve the exterior BEM Dirichlet-to-Neumann (DtN) map driven by the FEM
    /// interface pressure trace in `bem_boundary_values` (#1421, #2181).
    ///
    /// Interface nodes receive Dirichlet boundary data from
    /// `bem_boundary_values[node]`; any remaining BEM vertices receive the
    /// Sommerfeld radiation condition. Returns the solved exterior normal
    /// derivative `∂p/∂n` (`solution.boundary_velocity`) indexed by global
    /// node ID, without overwriting the Dirichlet pressure trace.
    ///
    /// # Errors
    /// Propagates errors from `BemSolver::solve`.
    pub(crate) fn solve_bem_system(
        &mut self,
        bem_boundary_values: &[Complex64],
        wavenumber: f64,
    ) -> KwaversResult<Vec<Complex64>> {
        let nv = self.bem_solver.vertices.len();
        if nv == 0 {
            return Ok(Vec::new());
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

        let mut boundary_flux = vec![Complex64::default(); nv];
        for &node in &self.interface.bem_interface_elements {
            if let (Some(dst), Ok(&flux)) = (
                boundary_flux.get_mut(node),
                solution.boundary_velocity.get([node]),
            ) {
                *dst = flux;
            }
        }

        Ok(boundary_flux)
    }

    fn assemble_helmholtz_coo(
        fem_mesh: &TetrahedralMesh,
        wavenumber: f64,
    ) -> KwaversResult<CooMatrix<Complex64>> {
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

        Ok(coo)
    }

    fn coo_to_csr(num_nodes: usize, coo: CooMatrix<Complex64>) -> CompressedSparseRowMatrix<Complex64> {
        let csr = coo.to_csr();
        let (values, col_indices, row_pointers) = csr.as_parts();
        CompressedSparseRowMatrix::new(
            num_nodes,
            num_nodes,
            values.to_vec(),
            col_indices.to_vec(),
            row_pointers.to_vec(),
            values.len(),
        )
    }

    /// Assemble the FEM Helmholtz matrix `K - k² M` with penalty enforcement
    /// at Dirichlet interface nodes.
    ///
    /// # Errors
    /// Returns a numerical error when an element Jacobian is singular.
    #[cfg(test)]
    pub(crate) fn assemble_system_matrix(
        &self,
        fem_mesh: &TetrahedralMesh,
        wavenumber: f64,
    ) -> KwaversResult<CompressedSparseRowMatrix<Complex64>> {
        let num_nodes = fem_mesh.nodes.len();
        let mut coo = Self::assemble_helmholtz_coo(fem_mesh, wavenumber)?;

        // Penalty enforcement for Dirichlet interface nodes.
        let penalty = 1.0e14;
        for &node_idx in &self.interface.fem_interface_nodes {
            if node_idx < num_nodes {
                coo.push(node_idx, node_idx, Complex64::from(penalty));
            }
        }

        Ok(Self::coo_to_csr(num_nodes, coo))
    }

    /// Assemble the unconstrained FEM Helmholtz matrix `K - k² M` for Neumann
    /// (DtN flux) boundary transfer (#2181).
    ///
    /// # Errors
    /// Returns a numerical error when an element Jacobian is singular.
    #[cfg(test)]
    pub(crate) fn assemble_neumann_system_matrix(
        &self,
        fem_mesh: &TetrahedralMesh,
        wavenumber: f64,
    ) -> KwaversResult<CompressedSparseRowMatrix<Complex64>> {
        let num_nodes = fem_mesh.nodes.len();
        let coo = Self::assemble_helmholtz_coo(fem_mesh, wavenumber)?;
        Ok(Self::coo_to_csr(num_nodes, coo))
    }

    /// Compute the exterior spherical radiation admittance `η = 1/r_eq - i k`
    /// matching the `e^{+ikr}` outgoing convention (`∂p/∂n ≈ (-1/r + i k) p`)
    /// using the surface-area-equivalent radius `r_eq = sqrt(S / 4π)` (#2181).
    pub(crate) fn exterior_robin_admittance(
        fem_mesh: &TetrahedralMesh,
        wavenumber: f64,
    ) -> Complex64 {
        let num_nodes = fem_mesh.nodes.len();
        let mut area_sum = 0.0_f64;
        for [n0, n1, n2] in fem_mesh.oriented_boundary_faces() {
            if n0 >= num_nodes || n1 >= num_nodes || n2 >= num_nodes {
                continue;
            }
            area_sum += Self::triangle_area(
                fem_mesh.nodes[n0].coordinates,
                fem_mesh.nodes[n1].coordinates,
                fem_mesh.nodes[n2].coordinates,
            );
        }
        let inv_r = if area_sum > 0.0 {
            let r_eq = (area_sum / (2.0 * TWO_PI)).sqrt();
            1.0 / r_eq
        } else {
            0.0
        };
        Complex64::new(inv_r, -wavenumber)
    }

    /// Assemble the Robin-preconditioned FEM Helmholtz matrix
    /// `K - k² M + η B` (#2181), where `B` is the consistent P1 boundary mass
    /// matrix over `fem_mesh.oriented_boundary_faces()`.
    ///
    /// # Errors
    /// Returns a numerical error when an element Jacobian is singular.
    pub(crate) fn assemble_robin_system_matrix(
        &self,
        fem_mesh: &TetrahedralMesh,
        wavenumber: f64,
        eta: Complex64,
    ) -> KwaversResult<CompressedSparseRowMatrix<Complex64>> {
        let num_nodes = fem_mesh.nodes.len();
        let mut coo = Self::assemble_helmholtz_coo(fem_mesh, wavenumber)?;

        for [n0, n1, n2] in fem_mesh.oriented_boundary_faces() {
            if n0 >= num_nodes || n1 >= num_nodes || n2 >= num_nodes {
                continue;
            }
            let area = Self::triangle_area(
                fem_mesh.nodes[n0].coordinates,
                fem_mesh.nodes[n1].coordinates,
                fem_mesh.nodes[n2].coordinates,
            );
            let diag = eta * (area / 6.0);
            let off = eta * (area / 12.0);
            let nodes = [n0, n1, n2];
            for (i, &r) in nodes.iter().enumerate() {
                for (j, &c) in nodes.iter().enumerate() {
                    coo.push(r, c, if i == j { diag } else { off });
                }
            }
        }

        Ok(Self::coo_to_csr(num_nodes, coo))
    }

    /// Solve the Robin-preconditioned FEM Helmholtz system
    /// `(K - k² M + η B) p = ∫_Γ N (q + η p_trace) dS` (#2181).
    ///
    /// At a fixed point `p = p_trace` with `q = DtN(p)`, the `η B p` terms
    /// cancel identically, recovering the exact coupled condition
    /// `(K - k² M) p = B DtN(p)`.
    ///
    /// # Errors
    /// Propagates errors from Leto's provider-owned complex solver.
    pub(crate) fn solve_robin_linear_system(
        &self,
        matrix: &CompressedSparseRowMatrix<Complex64>,
        fem_mesh: &TetrahedralMesh,
        boundary_flux: &[Complex64],
        boundary_trace: &[Complex64],
        eta: Complex64,
        fem_field: &mut [Complex64],
    ) -> KwaversResult<()> {
        let num_nodes = matrix.rows;
        let mut rhs = Array1::<Complex64>::from_elem(num_nodes, Complex64::default());

        for [n0, n1, n2] in fem_mesh.oriented_boundary_faces() {
            if n0 >= num_nodes || n1 >= num_nodes || n2 >= num_nodes {
                continue;
            }
            let area = Self::triangle_area(
                fem_mesh.nodes[n0].coordinates,
                fem_mesh.nodes[n1].coordinates,
                fem_mesh.nodes[n2].coordinates,
            );
            let g = |n: usize| {
                boundary_flux.get(n).copied().unwrap_or_default()
                    + eta * boundary_trace.get(n).copied().unwrap_or_default()
            };
            let g0 = g(n0);
            let g1 = g(n1);
            let g2 = g(n2);
            let g_sum = g0 + g1 + g2;
            let scale = Complex64::from(area / 12.0);
            rhs[n0] += scale * (g0 + g_sum);
            rhs[n1] += scale * (g1 + g_sum);
            rhs[n2] += scale * (g2 + g_sum);
        }

        Self::solve_with_rhs(matrix, &rhs, fem_field)
    }

    fn triangle_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
    }

    /// Solve the assembled FEM linear system with Dirichlet penalty BCs.
    ///
    /// # Errors
    /// Propagates errors from Leto's provider-owned complex solver.
    #[cfg(test)]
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

        Self::solve_with_rhs(matrix, &rhs, fem_field)
    }

    /// Solve the unconstrained FEM Helmholtz system `(K - k² M) p = ∫_Γ N (∂p/∂n) dS`
    /// driven by the nodal BEM outward normal flux `boundary_flux` (#2181).
    ///
    /// # Errors
    /// Propagates errors from Leto's provider-owned complex solver.
    #[cfg(test)]
    pub(crate) fn solve_neumann_linear_system(
        &self,
        matrix: &CompressedSparseRowMatrix<Complex64>,
        fem_mesh: &TetrahedralMesh,
        boundary_flux: &[Complex64],
        fem_field: &mut [Complex64],
    ) -> KwaversResult<()> {
        let num_nodes = matrix.rows;
        let mut rhs = Array1::<Complex64>::from_elem(num_nodes, Complex64::default());

        // Consistent P1 boundary triangle mass matrix:
        // ∫_T N_i (Σ_j N_j q_j) dS = (A / 12) * (q_i + q_0 + q_1 + q_2)
        for [n0, n1, n2] in fem_mesh.oriented_boundary_faces() {
            if n0 >= num_nodes || n1 >= num_nodes || n2 >= num_nodes {
                continue;
            }
            let area = Self::triangle_area(
                fem_mesh.nodes[n0].coordinates,
                fem_mesh.nodes[n1].coordinates,
                fem_mesh.nodes[n2].coordinates,
            );
            let q0 = boundary_flux.get(n0).copied().unwrap_or_default();
            let q1 = boundary_flux.get(n1).copied().unwrap_or_default();
            let q2 = boundary_flux.get(n2).copied().unwrap_or_default();
            let q_sum = q0 + q1 + q2;
            let scale = Complex64::from(area / 12.0);
            rhs[n0] += scale * (q0 + q_sum);
            rhs[n1] += scale * (q1 + q_sum);
            rhs[n2] += scale * (q2 + q_sum);
        }

        Self::solve_with_rhs(matrix, &rhs, fem_field)
    }

    fn solve_with_rhs(
        matrix: &CompressedSparseRowMatrix<Complex64>,
        rhs: &Array1<Complex64>,
        fem_field: &mut [Complex64],
    ) -> KwaversResult<()> {
        let num_nodes = matrix.rows;
        let dense_matrix = matrix.to_dense_array()?;
        let solution =
            kwavers_math::complex_solve(&dense_matrix, rhs).map_err(|error| match error {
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
