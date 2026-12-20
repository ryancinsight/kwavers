//! Operator-action layer for the FEM Helmholtz system `A = K − k²M`.
//!
//! Two implementations of the *same* discrete operator are provided:
//!
//! - [`CsrOperator`] applies the assembled CSR matrix by sparse
//!   matrix–vector product. It never densifies the system.
//! - [`ElementWiseOperator`] is the matrix-free action: per-element
//!   `4×4` matrices `K_e − k²M_e` are applied by gather/scatter over the
//!   mesh connectivity and the global matrix is never formed.
//!
//! This mirrors the matrix-free↔CSR parity discipline used by WaveSimFEM
//! (Le 2026, WaveSimFEM 1.1.0): two independent evaluations of one discrete
//! operator must agree to round-off, and that agreement is a standing test
//! (see `matrix_free_elementwise_matches_assembled_csr` in the solver
//! tests), not a one-off benchmark.
//!
//! ## Validity regime
//!
//! The element-wise operator represents the **unconstrained** operator
//! `A = K − k²M`. Boundary conditions are applied to the assembled matrix
//! by `FemBoundaryManager` (row/column elimination for Dirichlet, diagonal
//! terms for radiation), so the solver itself always runs on
//! [`CsrOperator`]; [`ElementWiseOperator`] is its parity twin for the
//! unconstrained system and the seed of a future fully matrix-free solve
//! once boundary conditions are expressed as operator corrections.

use super::FemHelmholtzSolver;
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;

/// A complex linear operator accessible only through its action `y = A·x`.
pub(super) trait ComplexOperator {
    /// Dimension of the (square) system.
    fn dimension(&self) -> usize;
    /// Compute `y = A·x`. `x` and `y` must both have length `dimension()`.
    fn apply(&self, x: &[Complex64], y: &mut [Complex64]);
}

/// Operator applying the assembled CSR system matrix by SpMV.
pub(super) struct CsrOperator<'a> {
    matrix: &'a CompressedSparseRowMatrix<Complex64>,
}

impl<'a> CsrOperator<'a> {
    pub(super) fn new(matrix: &'a CompressedSparseRowMatrix<Complex64>) -> Self {
        Self { matrix }
    }
}

impl ComplexOperator for CsrOperator<'_> {
    fn dimension(&self) -> usize {
        self.matrix.rows
    }

    fn apply(&self, x: &[Complex64], y: &mut [Complex64]) {
        let matrix = self.matrix;
        for row in 0..matrix.rows {
            let start = matrix.row_pointers[row];
            let end = matrix.row_pointers[row + 1];
            let mut sum = Complex64::new(0.0, 0.0);
            for offset in start..end {
                sum += matrix.values[offset] * x[matrix.col_indices[offset]];
            }
            y[row] = sum;
        }
    }
}

/// Matrix-free operator applying `A = K − k²M` element by element.
///
/// Stores only the per-element combined matrices and the mesh
/// connectivity: memory is `O(n_elements · 16)` complex values instead of
/// the assembled matrix, and no global assembly is performed.
pub(super) struct ElementWiseOperator {
    num_dofs: usize,
    connectivity: Vec<[usize; 4]>,
    element_matrices: Vec<[[Complex64; 4]; 4]>,
}

impl ComplexOperator for ElementWiseOperator {
    fn dimension(&self) -> usize {
        self.num_dofs
    }

    fn apply(&self, x: &[Complex64], y: &mut [Complex64]) {
        for out in y.iter_mut() {
            *out = Complex64::new(0.0, 0.0);
        }
        for (nodes, elem) in self.connectivity.iter().zip(self.element_matrices.iter()) {
            let local_x = [
                x[nodes[0]],
                x[nodes[1]],
                x[nodes[2]],
                x[nodes[3]],
            ];
            for i in 0..4 {
                let mut sum = Complex64::new(0.0, 0.0);
                for j in 0..4 {
                    sum += elem[i][j] * local_x[j];
                }
                y[nodes[i]] += sum;
            }
        }
    }
}

impl FemHelmholtzSolver {
    /// Build the matrix-free element-wise operator for the unconstrained
    /// system `A = K − k²M` from this solver's mesh and wavenumber.
    ///
    /// The per-element matrices come from the same
    /// [`LinearTetrahedron`](crate::forward::tetrahedron::LinearTetrahedron)
    /// path as assembly (`compute_element_matrices`), so the operator is
    /// the same discretisation the assembler builds — evaluated without
    /// forming the global matrix.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub(super) fn elementwise_operator(&self) -> KwaversResult<ElementWiseOperator> {
        let (stiffness, mass, _rhs) = self.compute_element_matrices()?;
        let k_sq = Complex64::from(self.config.wavenumber.powi(2));

        let mut connectivity = Vec::with_capacity(self.mesh.elements.len());
        let mut element_matrices = Vec::with_capacity(self.mesh.elements.len());
        for (idx, element) in self.mesh.elements.iter().enumerate() {
            connectivity.push(element.nodes);
            let mut combined = [[Complex64::new(0.0, 0.0); 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    combined[i][j] = stiffness[idx][[i, j]] - k_sq * mass[idx][[i, j]];
                }
            }
            element_matrices.push(combined);
        }

        Ok(ElementWiseOperator {
            num_dofs: self.mesh.nodes.len(),
            connectivity,
            element_matrices,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::config::FemHelmholtzConfig;
    use super::{ComplexOperator, CsrOperator};
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_grid::Grid;
    use kwavers_math::fft::Complex64;

    /// Matrix-free↔CSR operator parity, in the WaveSimFEM discipline:
    /// two independent evaluations of the same discrete operator
    /// `A = K − k²M` must agree to FP64 round-off.
    ///
    /// WaveSimFEM 1.1.0 claims `< 1e-13` waveform parity between its
    /// matrix-free and assembled-CSR engines; its own test suite asserts
    /// `rtol=1e-11, atol=1e-12·peak`. Here the operator action itself is
    /// compared on a grid-derived tetrahedral mesh (27 nodes, 48
    /// elements), so the bound is set at the same round-off class:
    /// max |Δy| < 1e-11 for O(1) inputs.
    /// # Panics
    /// - Panics if `Assembly failed`.
    ///
    #[test]
    fn matrix_free_elementwise_matches_assembled_csr() {
        let grid = Grid::new(3, 3, 3, 0.5, 0.5, 0.5).unwrap();
        let config = FemHelmholtzConfig {
            wavenumber: 2.0,
            radiation_boundary: false,
            ..Default::default()
        };
        let mut solver = super::super::FemHelmholtzSolver::from_grid(config, &grid).unwrap();
        let medium =
            kwavers_medium::HomogeneousMedium::new(1000.0, SOUND_SPEED_WATER_SIM, 0.0, 0.0, &grid);
        solver.assemble_system(&medium).expect("Assembly failed");

        let n = solver.system_matrix.rows;
        assert_eq!(n, 27);

        // Deterministic pseudo-random probe vector (LCG), O(1) entries.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64) / (u32::MAX as f64) - 0.5
        };
        let x: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(next(), next()))
            .collect();

        let csr = CsrOperator::new(&solver.system_matrix);
        let mut y_csr = vec![Complex64::new(0.0, 0.0); n];
        csr.apply(&x, &mut y_csr);

        let elementwise = solver.elementwise_operator().expect("operator build");
        let mut y_mf = vec![Complex64::new(0.0, 0.0); n];
        elementwise.apply(&x, &mut y_mf);

        let max_diff = y_csr
            .iter()
            .zip(y_mf.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-11,
            "element-wise and CSR operator actions must agree to round-off: max diff {max_diff:.3e}"
        );
    }
}
