//! FEM boundary condition manager.

use super::boundary_mass::{add_boundary_load, add_boundary_mass, add_nodal_boundary_mass};
use super::types::{BoundaryMassScheme, FemBoundaryCondition, FemBoundaryFace};
use crate::validation::{invalid_parameter, validate_node};
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

/// FEM boundary condition manager for variational solvers
#[derive(Debug)]
pub struct FemBoundaryManager {
    conditions: Vec<FemBoundaryCondition>,
}

impl FemBoundaryManager {
    /// Create new boundary manager
    #[must_use]
    pub fn new() -> Self {
        Self {
            conditions: Vec::new(),
        }
    }

    /// Clear all boundary conditions
    pub fn clear(&mut self) {
        self.conditions.clear();
    }

    /// Add Dirichlet boundary condition
    pub fn add_dirichlet(&mut self, node_values: Vec<(usize, Complex64)>) {
        self.conditions
            .push(FemBoundaryCondition::Dirichlet(node_values));
    }

    /// Add Neumann boundary condition
    pub fn add_neumann(&mut self, node_fluxes: Vec<(usize, Complex64)>) {
        self.conditions
            .push(FemBoundaryCondition::Neumann(node_fluxes));
    }

    /// Add a lumped, pre-integrated nodal Robin condition `(node, α_i, g_i)`
    /// (see [`FemBoundaryCondition::Robin`]). Prefer
    /// [`Self::add_robin_surface`], which integrates over the boundary faces.
    pub fn add_robin(&mut self, node_conditions: Vec<(usize, f64, Complex64)>) {
        self.conditions
            .push(FemBoundaryCondition::Robin(node_conditions));
    }

    /// Add a lumped nodal radiation condition `(node, w_i)` with boundary
    /// weights `w_i = ∫_Γ φ_i dS` (see [`FemBoundaryCondition::Radiation`]).
    /// Prefer [`Self::add_radiation_surface`].
    pub fn add_radiation(&mut self, weighted_nodes: Vec<(usize, f64)>) {
        self.conditions
            .push(FemBoundaryCondition::Radiation(weighted_nodes));
    }

    /// Add a Robin condition `∂u/∂n + αu = g` integrated over boundary
    /// triangles with the chosen boundary-mass scheme
    /// ([`BoundaryMassScheme::Consistent`] is the accurate default).
    pub fn add_robin_surface(
        &mut self,
        faces: Vec<FemBoundaryFace>,
        alpha: Complex64,
        g: Complex64,
        scheme: BoundaryMassScheme,
    ) {
        self.conditions.push(FemBoundaryCondition::RobinSurface {
            faces,
            alpha,
            g,
            scheme,
        });
    }

    /// Add a first-order Sommerfeld condition `∂u/∂n − iku = 0` integrated
    /// over boundary triangles.
    pub fn add_radiation_surface(
        &mut self,
        faces: Vec<FemBoundaryFace>,
        scheme: BoundaryMassScheme,
    ) {
        self.conditions
            .push(FemBoundaryCondition::RadiationSurface { faces, scheme });
    }

    /// Apply all boundary conditions to the FEM system
    ///
    /// # Theorem: boundary-form domain preservation
    ///
    /// Let `K, M ∈ C^(n×n)` and `f ∈ C^n` be the assembled FEM system.
    /// Boundary functionals are well-defined only when every boundary degree of
    /// freedom is in `[0, n)`. Dirichlet replacement sets the constrained row to
    /// the identity equation `u_i = g_i`; Neumann adds the boundary load
    /// contribution to `f_i`; Robin *adds* the boundary mass `α M_Γ` and the
    /// load `g ∫_Γ φ_i dS`; and the first-order Sommerfeld term adds
    /// `−ik M_Γ` (Robin with `α = −ik`). `M_Γ` is the consistent or lumped
    /// face mass for the surface variants and the caller's pre-integrated
    /// nodal weights for the nodal ones. None of them overwrites the
    /// assembled `(K − k²M)_ii` (kwavers #1923). The additive terms are
    /// applied first and the Dirichlet rows last, so the result does not
    /// depend on the order the conditions were added in.
    ///
    /// # Proof sketch
    ///
    /// Each operation modifies only rows or entries indexed by the boundary
    /// degree of freedom. If the index domain and matrix/vector dimensions are
    /// validated first, every CSR row access and RHS write is defined. The
    /// resulting algebraic equations are the nodal collocation of the weak
    /// boundary forms listed above.
    ///
    /// # Arguments
    /// * `stiffness` - Global stiffness matrix (modified in-place)
    /// * `mass` - Global mass matrix (modified in-place)
    /// * `rhs` - Right-hand side load vector (modified in-place)
    /// * `wavenumber` - Wavenumber k for radiation conditions
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn apply_all(
        &self,
        stiffness: &mut CompressedSparseRowMatrix<Complex64>,
        mass: &mut CompressedSparseRowMatrix<Complex64>,
        rhs: &mut Array1<Complex64>,
        wavenumber: f64,
    ) -> KwaversResult<()> {
        Self::validate_system(stiffness, mass, rhs)?;
        if !wavenumber.is_finite() {
            return Err(Self::invalid_value(
                "wavenumber",
                wavenumber,
                "Radiation boundary wavenumber must be finite",
            ));
        }

        // Additive terms first, Dirichlet identity rows last, so a Robin or
        // radiation face through a Dirichlet node cannot write into its
        // `u_i = g_i` row whatever order the conditions were added in
        // (kwavers #1935 review).
        for condition in &self.conditions {
            Self::apply_additive(condition, stiffness, rhs, wavenumber)?;
        }
        for condition in &self.conditions {
            if let FemBoundaryCondition::Dirichlet(node_values) = condition {
                Self::apply_dirichlet(stiffness, mass, rhs, node_values)?;
            }
        }

        Ok(())
    }

    /// Add one non-Dirichlet condition's operator and load terms.
    fn apply_additive(
        condition: &FemBoundaryCondition,
        stiffness: &mut CompressedSparseRowMatrix<Complex64>,
        rhs: &mut Array1<Complex64>,
        wavenumber: f64,
    ) -> KwaversResult<()> {
        match condition {
            FemBoundaryCondition::Dirichlet(_) => Ok(()),
            FemBoundaryCondition::Neumann(node_fluxes) => Self::apply_neumann(rhs, node_fluxes),
            FemBoundaryCondition::Robin(node_conditions) => {
                Self::apply_robin(stiffness, rhs, node_conditions)
            }
            FemBoundaryCondition::Radiation(weighted_nodes) => add_nodal_boundary_mass(
                stiffness,
                weighted_nodes,
                Self::radiation_coefficient(wavenumber),
            ),
            FemBoundaryCondition::RobinSurface {
                faces,
                alpha,
                g,
                scheme,
            } => {
                add_boundary_mass(stiffness, faces, *alpha, *scheme)?;
                add_boundary_load(rhs, faces, *g)
            }
            FemBoundaryCondition::RadiationSurface { faces, scheme } => add_boundary_mass(
                stiffness,
                faces,
                Self::radiation_coefficient(wavenumber),
                *scheme,
            ),
        }
    }

    fn invalid_value(parameter: &str, value: f64, reason: &str) -> KwaversError {
        KwaversError::Validation(ValidationError::InvalidValue {
            parameter: parameter.to_owned(),
            value,
            reason: reason.to_owned(),
        })
    }

    fn validate_system(
        stiffness: &CompressedSparseRowMatrix<Complex64>,
        mass: &CompressedSparseRowMatrix<Complex64>,
        rhs: &Array1<Complex64>,
    ) -> KwaversResult<()> {
        if stiffness.rows != stiffness.cols {
            return Err(invalid_parameter(
                "stiffness",
                format!(
                    "Stiffness matrix must be square, got {}x{}",
                    stiffness.rows, stiffness.cols
                ),
            ));
        }

        if mass.rows != stiffness.rows || mass.cols != stiffness.cols {
            return Err(invalid_parameter(
                "mass",
                format!(
                    "Mass matrix shape {}x{} must match stiffness shape {}x{}",
                    mass.rows, mass.cols, stiffness.rows, stiffness.cols
                ),
            ));
        }

        if rhs.len() != stiffness.rows {
            return Err(invalid_parameter(
                "rhs",
                format!(
                    "RHS length {} must match FEM system dimension {}",
                    rhs.len(),
                    stiffness.rows
                ),
            ));
        }

        Ok(())
    }

    /// Apply Dirichlet boundary conditions
    ///
    /// For Dirichlet conditions u_i = g_i, we modify the system:
    /// - Set diagonal K_ii = 1, zero off-diagonal elements in row i
    /// - Zero mass matrix row i
    /// - Set RHS`i` = g_i
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    fn apply_dirichlet(
        stiffness: &mut CompressedSparseRowMatrix<Complex64>,
        mass: &mut CompressedSparseRowMatrix<Complex64>,
        rhs: &mut Array1<Complex64>,
        node_values: &[(usize, Complex64)],
    ) -> KwaversResult<()> {
        for &(node_idx, bc_value) in node_values {
            validate_node(node_idx, rhs.len())?;
            // Set RHS first (before zeroing, to preserve bc_value)
            rhs[node_idx] = bc_value;
            // Zero the row (clears off-diagonals but preserves diagonal set below)
            stiffness.zero_row(node_idx);
            // Set diagonal to identity and apply boundary condition via RHS
            stiffness.add_value(node_idx, node_idx, Complex64::new(1.0, 0.0));
            mass.zero_row(node_idx);
        }

        Ok(())
    }

    /// Apply Neumann boundary conditions
    ///
    /// For Neumann conditions ∂u/∂n = g, the contribution appears
    /// in the load vector: f_i += ∫_∂Ω g φ_i dS
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    fn apply_neumann(
        rhs: &mut Array1<Complex64>,
        node_fluxes: &[(usize, Complex64)],
    ) -> KwaversResult<()> {
        for &(node_idx, flux_value) in node_fluxes {
            validate_node(node_idx, rhs.len())?;
            rhs[node_idx] += flux_value;
        }

        Ok(())
    }

    /// Apply lumped nodal Robin conditions `∂u/∂n + αu = g`:
    /// `A_ii += α_i`, `f_i += g_i` (pre-integrated nodal values).
    /// # Errors
    /// - Returns a validation error for a node outside the system or a
    ///   non-finite α.
    ///
    fn apply_robin(
        stiffness: &mut CompressedSparseRowMatrix<Complex64>,
        rhs: &mut Array1<Complex64>,
        node_conditions: &[(usize, f64, Complex64)],
    ) -> KwaversResult<()> {
        for &(node_idx, alpha, g_value) in node_conditions {
            validate_node(node_idx, rhs.len())?;
            if !alpha.is_finite() {
                return Err(Self::invalid_value(
                    "alpha",
                    alpha,
                    "Robin coefficient must be finite",
                ));
            }
            stiffness.add_value(node_idx, node_idx, Complex64::new(alpha, 0.0));
            rhs[node_idx] += g_value;
        }

        Ok(())
    }

    /// The first-order Sommerfeld condition `∂u/∂n = iku` (outgoing for the
    /// `e^{−iωt}` convention) enters the weak form as `−ik ∫_Γ u v dS`.
    fn radiation_coefficient(wavenumber: f64) -> Complex64 {
        Complex64::new(0.0, -wavenumber)
    }

    /// Get the number of boundary conditions
    #[must_use]
    pub fn len(&self) -> usize {
        self.conditions.len()
    }

    /// Check if no boundary conditions are defined
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }
}

impl Default for FemBoundaryManager {
    fn default() -> Self {
        Self::new()
    }
}
