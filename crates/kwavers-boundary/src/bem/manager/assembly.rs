//! BEM linear system assembly and solution reconstruction: the per-node
//! boundary map and the one Robin/Dirichlet/Neumann row assembly shared by
//! [`BemBoundaryManager::apply_all`] and
//! [`BemBoundaryManager::assemble_bem_system`].

use super::super::types::BemBoundaryCondition;
use super::BemBoundaryManager;
use crate::validation::{invalid_parameter, validate_finite, validate_node};
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

/// The condition on one boundary node. Radiation is stored as the Robin
/// condition it is on Γ, `α = −ik`, `g = 0` (see [`BemBoundaryManager`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum NodeBc {
    None,
    Dirichlet(Complex64),
    Neumann(Complex64),
    Robin(Complex64, Complex64),
}

impl BemBoundaryManager {
    /// Assemble the linear system Ax = b for the BEM solver.
    ///
    /// Combines H and G matrices according to the applied boundary conditions,
    /// moving known values to the RHS and placing unknowns in A. A node with
    /// a Dirichlet value is Dirichlet whatever else names it.
    /// # Errors
    /// - Returns a validation error when H and G are not both `n × n`.
    ///
    pub fn assemble_bem_system(
        &self,
        h_matrix: &CompressedSparseRowMatrix<Complex64>,
        g_matrix: &CompressedSparseRowMatrix<Complex64>,
        wavenumber: f64,
    ) -> KwaversResult<(CompressedSparseRowMatrix<Complex64>, Array1<Complex64>)> {
        let n = validate_shapes(h_matrix, g_matrix)?;
        let bc_map = self.build_bc_map(n, wavenumber);
        Ok(assemble_rows(h_matrix, g_matrix, &bc_map))
    }

    /// Reconstruct full pressure and velocity fields from the BEM solution vector.
    #[must_use]
    pub fn reconstruct_solution(
        &self,
        x: &Array1<Complex64>,
        wavenumber: f64,
    ) -> (Array1<Complex64>, Array1<Complex64>) {
        let n = x.len();
        let bc_map = self.build_bc_map(n, wavenumber);
        let mut pressure = Array1::from_elem([n], Complex64::default());
        let mut velocity = Array1::from_elem([n], Complex64::default());

        for i in 0..n {
            match bc_map[i] {
                NodeBc::Dirichlet(p_known) => {
                    pressure[i] = p_known;
                    velocity[i] = x[i];
                }
                NodeBc::Neumann(q_known) => {
                    pressure[i] = x[i];
                    velocity[i] = q_known;
                }
                NodeBc::Robin(alpha, g_known) => {
                    pressure[i] = x[i];
                    velocity[i] = g_known - x[i] * alpha;
                }
                NodeBc::None => {
                    pressure[i] = x[i];
                    velocity[i] = Complex64::default();
                }
            }
        }

        (pressure, velocity)
    }

    // ── Private helpers ───────────────────────────────────────────────────────

    /// The Robin coefficient of the surface radiation (impedance) condition
    /// `∂p/∂ν = ikp`. `α = −ik` is outgoing for `e^{−iωt}` only when ν
    /// points out of the acoustic medium (the interior CBIE with outward
    /// normals); with body normals on an exterior problem it is `+ik`.
    pub(super) fn radiation_alpha(wavenumber: f64) -> Complex64 {
        Complex64::new(0.0, -wavenumber)
    }

    /// One condition per node. Among the non-Dirichlet conditions the last
    /// one added wins; a Dirichlet value then overrides any of them, so the
    /// map does not depend on whether Dirichlet was added first or last
    /// (kwavers #1935 review). Nodes `≥ n` are skipped.
    pub(super) fn build_bc_map(&self, n: usize, wavenumber: f64) -> Vec<NodeBc> {
        let mut bc_map = vec![NodeBc::None; n];
        let mut set = |idx: usize, bc: NodeBc| {
            if let Some(slot) = bc_map.get_mut(idx) {
                *slot = bc;
            }
        };
        for condition in &self.conditions {
            match condition {
                BemBoundaryCondition::Dirichlet(_) => {}
                BemBoundaryCondition::Neumann(nodes) => {
                    for &(idx, q) in nodes {
                        set(idx, NodeBc::Neumann(q));
                    }
                }
                BemBoundaryCondition::Robin(nodes) => {
                    for &(idx, alpha, g) in nodes {
                        set(idx, NodeBc::Robin(Complex64::new(alpha, 0.0), g));
                    }
                }
                BemBoundaryCondition::Radiation(nodes) => {
                    let alpha = Self::radiation_alpha(wavenumber);
                    for &idx in nodes {
                        set(idx, NodeBc::Robin(alpha, Complex64::default()));
                    }
                }
            }
        }
        for condition in &self.conditions {
            if let BemBoundaryCondition::Dirichlet(nodes) = condition {
                for &(idx, p) in nodes {
                    set(idx, NodeBc::Dirichlet(p));
                }
            }
        }
        bc_map
    }

    /// Reject a node outside `[0, n)` or a non-finite Robin coefficient.
    pub(super) fn validate_conditions(&self, n: usize, wavenumber: f64) -> KwaversResult<()> {
        for condition in &self.conditions {
            match condition {
                BemBoundaryCondition::Dirichlet(nodes) | BemBoundaryCondition::Neumann(nodes) => {
                    nodes
                        .iter()
                        .try_for_each(|&(idx, _)| validate_node(idx, n))?;
                }
                BemBoundaryCondition::Robin(nodes) => {
                    for &(idx, alpha, _) in nodes {
                        validate_node(idx, n)?;
                        validate_finite("alpha", Complex64::new(alpha, 0.0))?;
                    }
                }
                BemBoundaryCondition::Radiation(nodes) => {
                    validate_finite("alpha", Self::radiation_alpha(wavenumber))?;
                    nodes.iter().try_for_each(|&idx| validate_node(idx, n))?;
                }
            }
        }
        Ok(())
    }
}

/// Reject `H`, `G` that are not both `n × n` for `n = H.rows`.
pub(super) fn validate_shapes(
    h_matrix: &CompressedSparseRowMatrix<Complex64>,
    g_matrix: &CompressedSparseRowMatrix<Complex64>,
) -> KwaversResult<usize> {
    let n = h_matrix.rows;
    if (h_matrix.cols, g_matrix.rows, g_matrix.cols) == (n, n, n) {
        Ok(n)
    } else {
        Err(invalid_parameter(
            "g_matrix",
            format!(
                "BEM shapes disagree: H {}x{}, G {}x{}",
                h_matrix.rows, h_matrix.cols, g_matrix.rows, g_matrix.cols
            ),
        ))
    }
}

/// `A x = b` from `H p = G q` with the per-node conditions in `bc_map`:
///
/// - Dirichlet `p_j` known: `b −= H_{:j} p_j`, unknown `q_j` gets `−G_{:j}`;
/// - Neumann `q_j` known: `b += G_{:j} q_j`, unknown `p_j` keeps `H_{:j}`;
/// - Robin `q_j = g_j − α_j p_j`: `b += G_{:j} g_j`, unknown `p_j` gets
///   `H_{:j} + α_j G_{:j}`, i.e. `(H + G·diag(α)) p = G g`
///   (Wrobel 2002, *The Boundary Element Method*, Vol. 1, §3.6);
/// - no condition: `H_{:j}` kept, `G_{:j}` dropped.
///
/// This is the only place the Robin algebra is written. Rows come out
/// sorted with duplicate columns summed. `bc_map.len()` must equal the
/// validated dimension `n`.
pub(super) fn assemble_rows(
    h_matrix: &CompressedSparseRowMatrix<Complex64>,
    g_matrix: &CompressedSparseRowMatrix<Complex64>,
    bc_map: &[NodeBc],
) -> (CompressedSparseRowMatrix<Complex64>, Array1<Complex64>) {
    let n = bc_map.len();
    let mut values = Vec::with_capacity(h_matrix.nnz);
    let mut col_indices = Vec::with_capacity(h_matrix.nnz);
    let mut row_pointers = Vec::with_capacity(n + 1);
    row_pointers.push(0);
    let mut b = Array1::from_elem([n], Complex64::default());
    let mut row_entries: Vec<(usize, Complex64)> = Vec::new();

    for (i, b_i) in b.iter_mut().enumerate() {
        row_entries.clear();
        let (h_vals, h_cols) = h_matrix.get_row(i);
        for (&val, &col) in h_vals.iter().zip(h_cols) {
            match bc_map[col] {
                NodeBc::Dirichlet(p_known) => *b_i -= val * p_known,
                NodeBc::Neumann(_) | NodeBc::Robin(_, _) | NodeBc::None => {
                    row_entries.push((col, val));
                }
            }
        }
        let (g_vals, g_cols) = g_matrix.get_row(i);
        for (&val, &col) in g_vals.iter().zip(g_cols) {
            match bc_map[col] {
                NodeBc::Dirichlet(_) => row_entries.push((col, -val)),
                NodeBc::Neumann(q_known) => *b_i += val * q_known,
                NodeBc::Robin(alpha, g_known) => {
                    *b_i += val * g_known;
                    row_entries.push((col, val * alpha));
                }
                NodeBc::None => {}
            }
        }
        // Stable: duplicate columns are summed in H-then-G storage order.
        row_entries.sort_by_key(|&(col, _)| col);
        let row_start = col_indices.len();
        for &(col, val) in &row_entries {
            match values.last_mut() {
                Some(last) if col_indices.len() > row_start && col_indices.last() == Some(&col) => {
                    *last += val;
                }
                _ => {
                    values.push(val);
                    col_indices.push(col);
                }
            }
        }
        row_pointers.push(col_indices.len());
    }

    let nnz = values.len();
    (
        CompressedSparseRowMatrix::new(n, n, values, col_indices, row_pointers, nnz),
        b,
    )
}
