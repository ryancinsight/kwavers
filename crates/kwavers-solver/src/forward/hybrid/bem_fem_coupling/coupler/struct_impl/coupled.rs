//! `solve_coupled` — iterative BEM-FEM coupling loop.

use kwavers_math::fft::Complex64;

use kwavers_core::error::KwaversResult;
use kwavers_mesh::tetrahedral::TetrahedralMesh;

use super::BemFemCoupler;

impl BemFemCoupler {
    /// Perform the coupled BEM-FEM solution via Dirichlet-to-Neumann (DtN) iteration.
    ///
    /// Each iteration:
    /// 1. Extract FEM pressure trace at the coupling interface.
    /// 2. Transfer FEM pressure trace to the BEM boundary (with relaxation).
    /// 3. Solve the exterior BEM system to obtain the normal derivative `∂p/∂n`
    ///    (`solution.boundary_velocity`) without overwriting the Dirichlet trace.
    /// 4. Assemble the Neumann boundary integral `∫_Γ N_i (∂p/∂n) dS` into the
    ///    FEM RHS and solve `(K - k² M) p = rhs`.
    /// 5. Measure the relative change in the FEM interface pressure trace.
    ///
    /// Stops when `residual < config.convergence_tolerance` or
    /// `config.max_iterations` is reached.
    ///
    /// # Errors
    /// Propagates errors from all sub-solve steps.
    pub fn solve_coupled(
        &mut self,
        fem_field: &mut Vec<Complex64>,
        bem_boundary_values: &mut Vec<Complex64>,
        fem_mesh: &TetrahedralMesh,
        wavenumber: f64,
    ) -> KwaversResult<f64> {
        self.convergence_history.clear();
        let mut residual = f64::INFINITY;

        let fem_matrix = self.assemble_neumann_system_matrix(fem_mesh, wavenumber)?;

        for iteration in 0..self.config.max_iterations {
            let fem_interface_before = self.extract_fem_interface(fem_field.as_slice())?;
            self.apply_to_bem_boundary(
                &fem_interface_before,
                bem_boundary_values.as_mut_slice(),
            )?;
            let boundary_flux =
                self.solve_bem_system(bem_boundary_values.as_slice(), wavenumber)?;
            self.solve_neumann_linear_system(
                &fem_matrix,
                fem_mesh,
                &boundary_flux,
                fem_field.as_mut_slice(),
            )?;
            let fem_interface_after = self.extract_fem_interface(fem_field.as_slice())?;
            let diff_sq: f64 = fem_interface_after
                .iter()
                .zip(&fem_interface_before)
                .map(|(a, b)| (*a - *b).norm_sqr())
                .sum();
            let norm_sq: f64 = fem_interface_after.iter().map(|a| a.norm_sqr()).sum();
            residual = if norm_sq > 0.0 {
                (diff_sq / norm_sq).sqrt()
            } else {
                diff_sq.sqrt()
            };

            self.convergence_history.push(residual);
            self.iteration_count = iteration + 1;

            if residual < self.config.convergence_tolerance {
                break;
            }
        }

        Ok(residual)
    }
}
