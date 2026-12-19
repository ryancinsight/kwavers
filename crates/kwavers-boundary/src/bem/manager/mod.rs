//! `BemBoundaryManager` — applies Dirichlet, Neumann, Robin, and radiation BCs
//! to the boundary integral equations.
//!
//! ## Mathematical Formulation
//!
//! ```text
//! BIE: c(p) + ∫_Γ G·∂p/∂n dΓ = ∫_Γ p·∂G/∂n dΓ
//! ```
//!
//! - **Dirichlet (Γ_D)**: p = g_D
//! - **Neumann (Γ_N)**: ∂p/∂n = g_N
//! - **Robin (Γ_R)**: ∂p/∂n + αp = g_R, i.e. `(H + G·diag(α)) p = G g`
//! - **Radiation**: the free-space Green's function satisfies the
//!   Sommerfeld condition at infinity by construction; on Γ this condition
//!   is the plane-wave impedance `∂p/∂n = ikp` (Robin with `α = −ik`).

mod assembly;

use super::types::BemBoundaryCondition;
use assembly::NodeBc;
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

/// BEM boundary condition manager for boundary element solvers.
#[derive(Debug)]
pub struct BemBoundaryManager {
    pub(self) conditions: Vec<BemBoundaryCondition>,
}

impl BemBoundaryManager {
    /// Create new boundary manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            conditions: Vec::new(),
        }
    }

    /// Clear all boundary conditions.
    pub fn clear(&mut self) {
        self.conditions.clear();
    }

    /// Add Dirichlet boundary condition.
    pub fn add_dirichlet(&mut self, node_values: Vec<(usize, Complex64)>) {
        self.conditions
            .push(BemBoundaryCondition::Dirichlet(node_values));
    }

    /// Add Neumann boundary condition.
    pub fn add_neumann(&mut self, node_derivatives: Vec<(usize, Complex64)>) {
        self.conditions
            .push(BemBoundaryCondition::Neumann(node_derivatives));
    }

    /// Add Robin boundary condition.
    pub fn add_robin(&mut self, node_conditions: Vec<(usize, f64, Complex64)>) {
        self.conditions
            .push(BemBoundaryCondition::Robin(node_conditions));
    }

    /// Add radiation boundary condition.
    pub fn add_radiation(&mut self, nodes: Vec<usize>) {
        self.conditions.push(BemBoundaryCondition::Radiation(nodes));
    }

    /// Apply all boundary conditions to the BEM system in place.
    ///
    /// Robin and radiation columns become `H ← H + G·diag(α)` (the same
    /// algebra as [`Self::assemble_bem_system`]) with `g_j` stored in
    /// `boundary_values`; Neumann stores `q_j`; Dirichlet zeroes rows `j` of
    /// H and G and stores `p_j`. Each node takes one condition, Dirichlet
    /// overriding the others, so the result does not depend on the order
    /// the conditions were added in (kwavers #1935 review).
    /// # Errors
    /// - Returns a validation error, before touching anything, when H, G
    ///   and `boundary_values` disagree in size, a node is out of range or a
    ///   Robin coefficient is not finite.
    ///
    pub fn apply_all(
        &self,
        h_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        g_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        boundary_values: &mut Array1<Complex64>,
        wavenumber: f64,
    ) -> KwaversResult<()> {
        let n = assembly::validate_shapes(h_matrix, g_matrix)?;
        if boundary_values.len() != n {
            return Err(crate::validation::invalid_parameter(
                "boundary_values",
                format!(
                    "BEM boundary values length {} must match system dimension {n}",
                    boundary_values.len()
                ),
            ));
        }
        self.validate_conditions(n, wavenumber)?;
        let bc_map = self.build_bc_map(n, wavenumber);

        let robin_only: Vec<NodeBc> = bc_map
            .iter()
            .map(|&bc| match bc {
                NodeBc::Robin(_, _) => bc,
                _ => NodeBc::None,
            })
            .collect();
        if robin_only.iter().any(|&bc| bc != NodeBc::None) {
            *h_matrix = assembly::assemble_rows(h_matrix, g_matrix, &robin_only).0;
        }

        for (j, &bc) in bc_map.iter().enumerate() {
            match bc {
                NodeBc::Dirichlet(p_known) => {
                    h_matrix.zero_row(j);
                    g_matrix.zero_row(j);
                    boundary_values[j] = p_known;
                }
                NodeBc::Neumann(q_known) => boundary_values[j] = q_known,
                NodeBc::Robin(_, g_known) => boundary_values[j] = g_known,
                NodeBc::None => {}
            }
        }
        Ok(())
    }

    /// Number of boundary conditions registered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.conditions.len()
    }

    /// True if no boundary conditions are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }
}

impl Default for BemBoundaryManager {
    fn default() -> Self {
        Self::new()
    }
}
