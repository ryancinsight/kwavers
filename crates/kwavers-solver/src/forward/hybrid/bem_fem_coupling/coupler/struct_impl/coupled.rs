//! `solve_coupled` — iterative BEM-FEM coupling loop.

use kwavers_math::fft::Complex64;

use kwavers_core::error::KwaversResult;
use kwavers_mesh::tetrahedral::TetrahedralMesh;

use super::BemFemCoupler;

impl BemFemCoupler {
    /// Perform the coupled BEM-FEM solution via Robin-preconditioned
    /// Dirichlet-to-Neumann (DtN) iteration (#2181).
    ///
    /// Uses the exterior spherical radiation admittance `η = 1/r_eq - i k`
    /// (matching the `e^{+ikr}` outgoing convention) to precondition the
    /// interface coupling:
    ///
    /// `(K - k² M + η B) p_{n+1} = B (DtN(p_n) + η p_n)`
    ///
    /// Each iteration:
    /// 1. Extract FEM pressure trace at the coupling interface.
    /// 2. Transfer FEM pressure trace to the BEM boundary (with relaxation).
    /// 3. Solve the exterior BEM system to obtain the normal derivative `∂p/∂n`
    ///    (`solution.boundary_velocity`) without overwriting the Dirichlet trace.
    /// 4. Assemble `∫_Γ N_i (∂p/∂n + η p_trace) dS` into the FEM RHS and solve
    ///    `(K - k² M + η B) p = rhs`.
    /// 5. Measure the relative change in the FEM interface pressure trace.
    ///
    /// At a fixed point `p_{n+1} = p_n = p`, the `η B p` terms cancel
    /// identically, recovering the exact coupled equation `(K - k² M) p = B DtN(p)`.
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

        let eta = Self::exterior_robin_admittance(fem_mesh, wavenumber);
        let fem_matrix = self.assemble_robin_system_matrix(fem_mesh, wavenumber, eta)?;

        for iteration in 0..self.config.max_iterations {
            let fem_interface_before = self.extract_fem_interface(fem_field.as_slice())?;
            self.apply_to_bem_boundary(
                &fem_interface_before,
                bem_boundary_values.as_mut_slice(),
            )?;
            let boundary_flux =
                self.solve_bem_system(bem_boundary_values.as_slice(), wavenumber)?;
            self.solve_robin_linear_system(
                &fem_matrix,
                fem_mesh,
                &boundary_flux,
                bem_boundary_values.as_slice(),
                eta,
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
