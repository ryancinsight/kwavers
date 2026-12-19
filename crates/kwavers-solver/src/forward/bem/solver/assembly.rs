use super::BemSolver;
use crate::forward::bem::burton_miller::{
    AcousticSide, BurtonMillerAssembler, BurtonMillerConfig, Coupling, Discretisation,
};
use crate::forward::bem::gmres::{solve_complex, ComplexSolve};
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use kwavers_math::linear_algebra::sparse::CompressedSparseRowMatrix;
use leto::{Array1, Array2};

impl BemSolver {
    /// Assemble the conventional boundary integral equation `H p = G q` at
    /// the mesh nodes.
    ///
    /// The medium is inside the mesh (normals point out of it), the elements
    /// are continuous linear and collocated at the nodes, and the free term
    /// is the polyhedral solid-angle fraction from the rigid-body identity,
    /// all through [`BurtonMillerAssembler`] with α = 0. H and G are stored
    /// for the boundary-condition manager.
    ///
    /// # Errors
    /// Returns an error if the mesh or wavenumber is invalid (see
    /// [`BurtonMillerAssembler::assemble`]).
    pub fn assemble_system(&mut self) -> KwaversResult<()> {
        if self.vertices.is_empty() {
            return Ok(());
        }
        let config = self
            .assembler_config()
            .with_coupling(Coupling::Cbie)
            .with_side(AcousticSide::Interior)
            .with_discretisation(Discretisation::NodalLinear);
        let system =
            BurtonMillerAssembler::new(config).assemble(&self.vertices, &self.triangles)?;
        self.h_matrix = Some(dense_to_csr(&system.h));
        self.g_matrix = Some(dense_to_csr(&system.g));
        Ok(())
    }

    /// The shared assembler configuration at this solver's wavenumber.
    pub(super) fn assembler_config(&self) -> BurtonMillerConfig {
        let mut config = BurtonMillerConfig::new(self.config.frequency, self.config.sound_speed)
            .with_coupling(self.config.coupling);
        config.wavenumber = self.config.wavenumber;
        config
    }

    /// Solve a dense complex BEM system with this solver's linear-solve
    /// settings.
    ///
    /// # Errors
    /// Propagates [`solve_complex`] errors, including non-convergence.
    pub(super) fn solve_dense(
        &self,
        a: &Array2<Complex64>,
        b: &Array1<Complex64>,
    ) -> KwaversResult<Array1<Complex64>> {
        let method = if self.config.use_direct_solver {
            ComplexSolve::Direct
        } else {
            ComplexSolve::Gmres {
                tolerance: self.config.tolerance,
                max_iterations: self.config.max_iterations,
            }
        };
        solve_complex(a, b, method)
    }
}

/// Store a dense matrix in the (fully populated) CSR form the boundary
/// condition manager consumes.
fn dense_to_csr(dense: &Array2<Complex64>) -> CompressedSparseRowMatrix<Complex64> {
    let [rows, cols] = dense.shape();
    CompressedSparseRowMatrix {
        rows,
        cols,
        values: dense.iter().copied().collect(),
        col_indices: (0..rows).flat_map(|_| 0..cols).collect(),
        row_pointers: (0..=rows).map(|i| i * cols).collect(),
        nnz: rows * cols,
    }
}

/// Expand a CSR matrix to dense storage for the dense solvers.
pub(super) fn csr_to_dense(csr: &CompressedSparseRowMatrix<Complex64>) -> Array2<Complex64> {
    let mut dense = Array2::zeros((csr.rows, csr.cols));
    for (row, window) in csr.row_pointers.windows(2).enumerate() {
        for ptr in window[0]..window[1] {
            dense[[row, csr.col_indices[ptr]]] += csr.values[ptr];
        }
    }
    dense
}
