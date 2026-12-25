use super::BemSolver;
use crate::forward::bem::burton_miller::{
    AcousticSide, BurtonMillerAssembler, BurtonMillerConfig, Coupling, Discretisation,
};
use crate::forward::bem::gmres::ComplexSolve;
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use kwavers_math::linear_algebra::sparse::CompressedSparseRowMatrix;
use leto::{Array1, Array2};

/// A cached assembly with the assembler configuration and the mesh it was
/// built for.
///
/// The configuration carries the wavenumber, so a solve at another
/// wavenumber (or coupling, side or discretisation) misses the cache and
/// reassembles instead of reusing operators of an earlier frequency
/// (kwavers #1910). [`BemSolver::vertices`] and [`BemSolver::triangles`]
/// are public, so the mesh is part of the key too: an in-place edit of
/// either reassembles as well.
#[derive(Debug)]
pub(super) struct Assembled<T> {
    pub(super) config: BurtonMillerConfig,
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    pub(super) value: T,
}

impl<T> Assembled<T> {
    /// `value`, assembled for `config` on the mesh `vertices`, `triangles`.
    pub(super) fn new(
        config: BurtonMillerConfig,
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        value: T,
    ) -> Self {
        Self {
            config,
            vertices: vertices.to_vec(),
            triangles: triangles.to_vec(),
            value,
        }
    }

    /// Take the cached assembly out of `slot` if it was built for `config`
    /// on this mesh, otherwise build a new one. The caller puts it back.
    ///
    /// # Errors
    /// Propagates the errors of `build`.
    pub(super) fn take_or_build(
        slot: &mut Option<Self>,
        config: BurtonMillerConfig,
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        build: impl FnOnce(BurtonMillerConfig, &[[f64; 3]], &[[usize; 3]]) -> KwaversResult<T>,
    ) -> KwaversResult<Self> {
        match slot.take() {
            Some(cached)
                if cached.config == config
                    && cached.vertices == vertices
                    && cached.triangles == triangles =>
            {
                Ok(cached)
            }
            _ => Ok(Self::new(
                config,
                vertices,
                triangles,
                build(config, vertices, triangles)?,
            )),
        }
    }
}

/// The CBIE matrices `H p = G q` in the CSR form the boundary-condition
/// manager consumes.
#[derive(Debug)]
pub(super) struct CbieMatrices {
    pub(super) h: CompressedSparseRowMatrix<Complex64>,
    pub(super) g: CompressedSparseRowMatrix<Complex64>,
}

impl BemSolver {
    /// Assemble the conventional boundary integral equation `H p = G q` at
    /// the mesh nodes, at [`super::BemConfig::wavenumber`].
    ///
    /// The medium is inside the mesh (normals point out of it), the elements
    /// are continuous linear and collocated at the nodes, and the free term
    /// is the polyhedral solid-angle fraction from the rigid-body identity,
    /// all through [`BurtonMillerAssembler`] with α = 0. H and G are stored
    /// for the boundary-condition manager, with the configuration and mesh
    /// they were built for.
    ///
    /// # Errors
    /// Returns an error if the mesh or wavenumber is invalid (see
    /// [`BurtonMillerAssembler::assemble`]).
    pub fn assemble_system(&mut self) -> KwaversResult<()> {
        if self.vertices.is_empty() {
            return Ok(());
        }
        let config = self.cbie_config();
        let value = assemble_cbie(config, &self.vertices, &self.triangles)?;
        self.cbie = Some(Assembled::new(
            config,
            &self.vertices,
            &self.triangles,
            value,
        ));
        Ok(())
    }

    /// The assembler configuration of the CBIE at this solver's wavenumber.
    pub(super) fn cbie_config(&self) -> BurtonMillerConfig {
        self.assembler_config()
            .with_coupling(Coupling::Cbie)
            .with_side(AcousticSide::Interior)
            .with_discretisation(Discretisation::NodalLinear)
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
    /// Propagates [`crate::forward::bem::gmres::ComplexSolveWorkspace::solve`] errors, including non-convergence.
    pub(super) fn solve_dense(
        &mut self,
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
        self.complex_workspace.solve(a, b, method)
    }
}

/// The CBIE matrices for `config` on the mesh.
///
/// # Errors
/// Propagates [`BurtonMillerAssembler::assemble`] errors.
pub(super) fn assemble_cbie(
    config: BurtonMillerConfig,
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> KwaversResult<CbieMatrices> {
    let system = BurtonMillerAssembler::new(config).assemble(vertices, triangles)?;
    Ok(CbieMatrices {
        h: dense_to_csr(&system.h),
        g: dense_to_csr(&system.g),
    })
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
