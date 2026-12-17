use super::{PstdSemCouplingConfig, SpectralCouplingInterface};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_mesh::tetrahedral::TetrahedralMesh;
use leto::{Array2, Array3};

/// Interface relaxation weight `θ` of the symmetric exchange: each side moves
/// half-way towards the other side's resampled trace.
const INTERFACE_RELAXATION: f64 = 0.5;

/// `y = W · x` for a dense weight matrix (columns beyond `x` contribute 0).
fn apply_rows(weights: &Array2<f64>, x: &[f64]) -> Vec<f64> {
    let [rows, cols] = weights.shape();
    (0..rows)
        .map(|r| (0..cols.min(x.len())).map(|c| weights[[r, c]] * x[c]).sum())
        .collect()
}

/// PSTD-SEM Spectral Coupler
#[derive(Debug)]
pub struct PstdSemCoupler {
    pub(super) config: PstdSemCouplingConfig,
    pub(super) interface: SpectralCouplingInterface,
    convergence_history: Vec<f64>,
    time_step: usize,
}

impl PstdSemCoupler {
    /// Create new PSTD-SEM spectral coupler
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(
        config: PstdSemCouplingConfig,
        pstd_grid: &Grid,
        sem_mesh: &TetrahedralMesh,
    ) -> KwaversResult<Self> {
        let interface = SpectralCouplingInterface::new(pstd_grid, sem_mesh, &config)?;

        Ok(Self {
            config,
            interface,
            convergence_history: Vec::new(),
            time_step: 0,
        })
    }

    /// Perform spectral coupling between PSTD and SEM fields.
    ///
    /// Both interface traces are resampled onto the other side with the
    /// interface's linear-reproducing moving-least-squares weights (rows sum
    /// to 1 and map a linear field onto itself): the modal
    /// transform maps SEM nodes to PSTD points and the projection maps PSTD
    /// points to SEM nodes. Each side is then relaxed towards the other,
    /// `p ← p + θ (T·s − p)` and `s ← s + θ (P·p − s)` with `θ = ½`, a
    /// symmetric (Jacobi) interface average in the sense of the overlapping
    /// Schwarz exchange (Quarteroni & Valli 1999, *Domain Decomposition
    /// Methods for PDEs*, Sec. 1.2). Traces of one continuous linear field
    /// are a fixed point, so repeated calls no longer accumulate the SEM pressure into
    /// the PSTD interface, and the SEM side now receives PSTD data (#1419).
    ///
    /// Returns the continuity residual `max |P·p − s|` before relaxation.
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] if an interface node lies
    ///   outside `sem_field`.
    ///
    pub fn couple_fields(
        &mut self,
        pstd_field: &mut Array3<f64>,
        sem_field: &mut Vec<f64>,
        pstd_grid: &Grid,
        _sem_mesh: &TetrahedralMesh,
    ) -> KwaversResult<f64> {
        let pstd_interface = self.extract_pstd_interface(pstd_field)?;
        let sem_interface = self.extract_sem_interface(sem_field.as_slice())?;

        let sem_on_pstd = apply_rows(&self.interface.modal_transform, &sem_interface);
        let pstd_on_sem = apply_rows(&self.interface.projection_matrix, &pstd_interface);

        let residual = pstd_on_sem
            .iter()
            .zip(&sem_interface)
            .fold(0.0f64, |m, (&p, &s)| m.max((p - s).abs()));

        for ((&(i, j, k), &p), &target) in self
            .interface
            .pstd_interface_points
            .iter()
            .zip(&pstd_interface)
            .zip(&sem_on_pstd)
        {
            pstd_field[[i, j, k]] = INTERFACE_RELAXATION.mul_add(target - p, p);
        }
        // Assigned from the pre-coupling snapshot, so a node listed twice
        // receives the same value once.
        for ((&node, &s), &target) in self
            .interface
            .sem_interface_nodes
            .iter()
            .zip(&sem_interface)
            .zip(&pstd_on_sem)
        {
            sem_field[node] = INTERFACE_RELAXATION.mul_add(target - s, s);
        }

        if self.config.stabilization_alpha > 0.0 {
            self.apply_stabilization(pstd_field, pstd_grid)?;
        }

        self.convergence_history.push(residual);
        self.time_step += 1;

        Ok(residual)
    }

    fn extract_pstd_interface(&self, pstd_field: &Array3<f64>) -> KwaversResult<Vec<f64>> {
        let mut interface_values = Vec::with_capacity(self.interface.pstd_interface_points.len());
        for &(i, j, k) in &self.interface.pstd_interface_points {
            interface_values.push(pstd_field[[i, j, k]]);
        }
        Ok(interface_values)
    }

    fn extract_sem_interface(&self, sem_field: &[f64]) -> KwaversResult<Vec<f64>> {
        let mut interface_values = Vec::with_capacity(self.interface.sem_interface_nodes.len());
        for &node_idx in &self.interface.sem_interface_nodes {
            let value = sem_field.get(node_idx).ok_or_else(|| {
                KwaversError::InvalidInput(format!(
                    "SEM interface node index {} is out of bounds (sem_field len {})",
                    node_idx,
                    (sem_field.len())
                ))
            })?;
            interface_values.push(*value);
        }
        Ok(interface_values)
    }

    fn apply_stabilization(&self, field: &mut Array3<f64>, grid: &Grid) -> KwaversResult<()> {
        for &(i, j, k) in &self.interface.pstd_interface_points {
            if i > 0 && i < grid.nx - 1 && j > 0 && j < grid.ny - 1 && k > 0 && k < grid.nz - 1 {
                let laplacian = 6.0f64.mul_add(
                    -field[[i, j, k]],
                    field[[i - 1, j, k]]
                        + field[[i + 1, j, k]]
                        + field[[i, j - 1, k]]
                        + field[[i, j + 1, k]]
                        + field[[i, j, k - 1]]
                        + field[[i, j, k + 1]],
                );
                field[[i, j, k]] += self.config.stabilization_alpha * laplacian;
            }
        }
        Ok(())
    }

    /// Get convergence history
    #[must_use]
    pub fn convergence_history(&self) -> &[f64] {
        &self.convergence_history
    }

    /// Check if coupling has converged
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[must_use]
    pub fn has_converged(&self, tolerance: f64) -> bool {
        if (self.convergence_history.len()) < 2 {
            return false;
        }
        let last_residual = *self.convergence_history.last().unwrap();
        last_residual < tolerance
    }

    /// Reset convergence tracking
    pub fn reset_convergence(&mut self) {
        self.convergence_history.clear();
    }
}
