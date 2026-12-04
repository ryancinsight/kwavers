use super::FemHelmholtzSolver;
use crate::forward::tetrahedron::LinearTetrahedron;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::fft::Complex64;
use leto::{Array1, Array2};

/// Per-element FEM assembly arrays: stiffness `K_e`, consistent mass `M_e`, and
/// RHS `f_e`, one entry per mesh element.
type ElementMatrices = (
    Vec<Array2<Complex64>>,
    Vec<Array2<Complex64>>,
    Vec<Array1<Complex64>>,
);

impl FemHelmholtzSolver {
    /// Compute per-element stiffness K_e, consistent mass M_e, and RHS f_e.
    ///
    /// P1 element maps come from [`LinearTetrahedron`]:
    /// ```text
    /// ∇ξ₀ = (−1,−1,−1), ∇ξ₁ = (1,0,0), ∇ξ₂ = (0,1,0), ∇ξ₃ = (0,0,1)
    /// ∇φᵢ = J^{−T} ∇ξᵢ
    /// ```
    /// # Errors
    /// - Returns [`crate::KwaversError::Numerical`] if the precondition for a Numerical-class constraint is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn compute_element_matrices(&self) -> KwaversResult<ElementMatrices> {
        let mut element_stiffness = Vec::with_capacity(self.mesh.elements.len());
        let mut element_mass = Vec::with_capacity(self.mesh.elements.len());
        let mut element_rhs = Vec::with_capacity(self.mesh.elements.len());

        for element in &self.mesh.elements {
            let p0 = self.mesh.nodes[element.nodes[0]].coordinates;
            let p1 = self.mesh.nodes[element.nodes[1]].coordinates;
            let p2 = self.mesh.nodes[element.nodes[2]].coordinates;
            let p3 = self.mesh.nodes[element.nodes[3]].coordinates;

            let tet = LinearTetrahedron::new([p0, p1, p2, p3]).ok_or(KwaversError::Numerical(
                NumericalError::SingularMatrix {
                    operation: "element_assembly".to_owned(),
                    condition_number: 0.0,
                },
            ))?;

            // Stiffness: K_ij = V (∇φᵢ · ∇φⱼ)
            let stiffness = tet.stiffness();
            let k_elem = Array2::<Complex64>::from_shape_fn([4, 4], |[r, c]| {
                Complex64::from(stiffness[r][c])
            });

            // Consistent mass: M_ii = V/10, M_ij = V/20 (i≠j)
            let mass = tet.mass();
            let m_elem =
                Array2::<Complex64>::from_shape_fn([4, 4], |[r, c]| Complex64::from(mass[r][c]));

            element_stiffness.push(k_elem);
            element_mass.push(m_elem);
            element_rhs.push(Array1::<Complex64>::from_elem(4, Complex64::default()));
        }

        Ok((element_stiffness, element_mass, element_rhs))
    }
}
