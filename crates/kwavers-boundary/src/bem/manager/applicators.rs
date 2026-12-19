//! Private BC applicators: Dirichlet, Neumann, Robin, Radiation.

use super::BemBoundaryManager;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

impl BemBoundaryManager {
    /// Apply Dirichlet BCs (p = g): zero the row in H/G and store g in RHS.
    pub(super) fn apply_dirichlet(
        h_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        g_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        boundary_values: &mut Array1<Complex64>,
        node_values: &[(usize, Complex64)],
    ) -> KwaversResult<()> {
        for &(node_idx, bc_value) in node_values {
            h_matrix.zero_row(node_idx);
            g_matrix.zero_row(node_idx);
            boundary_values[node_idx] = bc_value;
        }
        Ok(())
    }

    /// Apply Neumann BCs (∂p/∂n = g): store the derivative value in RHS.
    pub(super) fn apply_neumann(
        _h_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        _g_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        boundary_values: &mut Array1<Complex64>,
        node_derivatives: &[(usize, Complex64)],
    ) -> KwaversResult<()> {
        for &(node_idx, deriv_value) in node_derivatives {
            boundary_values[node_idx] = deriv_value;
        }
        Ok(())
    }

    /// Apply Robin BCs (∂p/∂n + αp = g).
    ///
    /// Substituting `q = g − αp` into `H p = G q` gives
    /// `(H + G·diag(α)) p = G g`: column `j` of G, scaled by `α_j`, is added
    /// to column `j` of H, and `g_j` is stored in `boundary_values` for the
    /// caller's `G g` (Wrobel 2002, *The Boundary Element Method*, Vol. 1,
    /// §3.6 on impedance conditions). This is the operator
    /// [`BemBoundaryManager::assemble_bem_system`] builds; it used to
    /// overwrite `H_jj` with α instead (kwavers #1923).
    pub(super) fn apply_robin(
        h_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        g_matrix: &CompressedSparseRowMatrix<Complex64>,
        boundary_values: &mut Array1<Complex64>,
        node_conditions: &[(usize, f64, Complex64)],
    ) -> KwaversResult<()> {
        let columns: Vec<(usize, Complex64, Complex64)> = node_conditions
            .iter()
            .map(|&(node, alpha, g)| (node, Complex64::new(alpha, 0.0), g))
            .collect();
        Self::add_robin_columns(h_matrix, g_matrix, boundary_values, &columns)
    }

    /// Apply radiation BCs on Γ as the impedance condition `∂p/∂n = ikp`.
    ///
    /// The free-space Green's function already satisfies the Sommerfeld
    /// condition at infinity, so for the exterior problem no extra term is
    /// needed there. A "radiation" condition *on the surface* is the
    /// plane-wave (ρc) impedance boundary, i.e. Robin with `α = −ik`, `g = 0`:
    /// `H += −ik G·diag(1_Γrad)`. The old `H_jj = −ik` substitution was not a
    /// boundary integral term at all.
    pub(super) fn apply_radiation(
        h_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        g_matrix: &CompressedSparseRowMatrix<Complex64>,
        boundary_values: &mut Array1<Complex64>,
        wavenumber: f64,
        nodes: &[usize],
    ) -> KwaversResult<()> {
        let alpha = Self::radiation_alpha(wavenumber);
        let columns: Vec<(usize, Complex64, Complex64)> = nodes
            .iter()
            .map(|&node| (node, alpha, Complex64::default()))
            .collect();
        Self::add_robin_columns(h_matrix, g_matrix, boundary_values, &columns)
    }

    /// The Robin coefficient of the surface radiation (impedance) condition.
    pub(super) fn radiation_alpha(wavenumber: f64) -> Complex64 {
        Complex64::new(0.0, -wavenumber)
    }

    /// `H ← H + G·diag(α)` over the listed columns (other columns of G are
    /// not touched), merged by column on the union pattern, and
    /// `boundary_values[j] = g_j`.
    fn add_robin_columns(
        h_matrix: &mut CompressedSparseRowMatrix<Complex64>,
        g_matrix: &CompressedSparseRowMatrix<Complex64>,
        boundary_values: &mut Array1<Complex64>,
        columns: &[(usize, Complex64, Complex64)],
    ) -> KwaversResult<()> {
        let n = h_matrix.cols;
        if (g_matrix.rows, g_matrix.cols) != (h_matrix.rows, n) || boundary_values.len() != n {
            return Err(invalid_parameter(
                "g_matrix",
                format!(
                    "BEM shapes disagree: H {}x{}, G {}x{}, boundary values {}",
                    h_matrix.rows,
                    n,
                    g_matrix.rows,
                    g_matrix.cols,
                    boundary_values.len()
                ),
            ));
        }
        let mut scale: Vec<Option<Complex64>> = vec![None; n];
        for &(node, alpha, _) in columns {
            if node >= n {
                return Err(invalid_parameter(
                    "node_idx",
                    format!("BEM boundary node {node} is outside system dimension {n}"),
                ));
            }
            if !(alpha.re.is_finite() && alpha.im.is_finite()) {
                return Err(invalid_parameter(
                    "alpha",
                    format!("Robin coefficient must be finite, got {alpha}"),
                ));
            }
            scale[node] = Some(alpha);
        }

        let mut values = Vec::new();
        let mut col_indices = Vec::new();
        let mut row_pointers = Vec::with_capacity(g_matrix.rows + 1);
        row_pointers.push(0);
        for row in 0..g_matrix.rows {
            let (g_values, g_cols) = g_matrix.get_row(row);
            for (&value, &col) in g_values.iter().zip(g_cols) {
                if let Some(alpha) = scale.get(col).copied().flatten() {
                    values.push(value * alpha);
                    col_indices.push(col);
                }
            }
            row_pointers.push(values.len());
        }
        let nnz = values.len();
        let g_alpha = CompressedSparseRowMatrix::new(
            g_matrix.rows,
            n,
            values,
            col_indices,
            row_pointers,
            nnz,
        );
        let one = Complex64::new(1.0, 0.0);
        *h_matrix = h_matrix
            .linear_combination(one, &g_alpha, one)
            .map_err(|reason| invalid_parameter("h_matrix", reason))?;
        for &(node, _, g) in columns {
            boundary_values[node] = g;
        }
        Ok(())
    }
}

fn invalid_parameter(parameter: &str, reason: String) -> KwaversError {
    KwaversError::Validation(ValidationError::InvalidParameter {
        parameter: parameter.to_owned(),
        reason,
    })
}
