//! DG projection and basis operations
//!
//! This module handles projection of fields onto the DG basis and
//! related operations for discontinuous Galerkin methods.

use super::core::DGSolver;
use super::topology::{CoefficientLayout, DgTopology};
use kwavers_core::error::KwaversError;
use kwavers_core::error::KwaversResult;
use leto::Array3;

/// Build the 1-D Lagrange interpolation matrix `L[i, j]` mapping values at
/// `src_nodes` to values at `dst_nodes`.
fn lagrange_transfer_1d(src_nodes: &[f64], dst_nodes: &[f64]) -> Vec<f64> {
    let n = src_nodes.len();
    let m = dst_nodes.len();
    let mut mat = vec![0.0_f64; m * n];
    for (i, &x) in dst_nodes.iter().enumerate() {
        for j in 0..n {
            let xj = src_nodes[j];
            let mut basis = 1.0_f64;
            for (k, &xk) in src_nodes.iter().enumerate() {
                if k != j {
                    basis *= (x - xk) / (xj - xk);
                }
            }
            mat[i * n + j] = basis;
        }
    }
    mat
}

/// Apply a 1-D transfer matrix `op` (`n × n`, row-major) separably along each
/// active axis of a tensor-product element buffer of length `topology.nodes_per_element`.
fn apply_separable_transfer(
    topology: CoefficientLayout,
    op: &[f64],
    n: usize,
    buf: &mut [f64],
    scratch: &mut [f64],
) {
    let CoefficientLayout::TensorProduct(topo) = topology else {
        return;
    };
    let n_nodes_elem = topo.nodes_per_element;
    for (axis, active) in topo.active_axes.iter().copied().enumerate() {
        if !active {
            continue;
        }
        scratch[..n_nodes_elem].fill(0.0);
        for dst_node in 0..n_nodes_elem {
            let dst_coords = topo.node_coords(dst_node);
            let dst_i = dst_coords[axis];
            let row = dst_i * n;
            let mut acc = 0.0_f64;
            for src_j in 0..n {
                let src_node = topo.node_with_axis(dst_node, axis, src_j);
                acc = op[row + src_j].mul_add(buf[src_node], acc);
            }
            scratch[dst_node] = acc;
        }
        buf[..n_nodes_elem].copy_from_slice(&scratch[..n_nodes_elem]);
    }
}

impl DGSolver {
    /// Equispaced grid-sample reference coordinates on `[-1, 1)` matching the
    /// element span `n_nodes * dx`: `ξ_grid[j] = -1 + 2*j/n_nodes`.
    fn equispaced_ref_nodes(&self) -> Vec<f64> {
        let n = self.n_nodes;
        let inv_n = 2.0 / n as f64;
        (0..n).map(|j| (j as f64).mul_add(inv_n, -1.0)).collect()
    }

    pub(super) fn ensure_rk_workspace(&mut self, dim: (usize, usize, usize)) {
        if self.rk_original.shape() != [dim.0, dim.1, dim.2] {
            self.rk_original = Array3::zeros(dim);
            self.rk_stage = Array3::zeros(dim);
            self.rk_rhs = Array3::zeros(dim);
        }
    }

    /// Project a field onto the DG basis
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn project_to_dg(&mut self, field: &Array3<f64>) -> KwaversResult<()> {
        if field.shape() != [self.grid.nx, self.grid.ny, self.grid.nz] {
            return Err(KwaversError::InvalidInput(format!(
                "project_to_dg field shape {:?} does not match grid ({}, {}, {})",
                field.shape(),
                self.grid.nx,
                self.grid.ny,
                self.grid.nz
            )));
        }

        let topology = DgTopology::from_grid(&self.grid, self.n_nodes)?;
        let dim = (topology.n_elements, topology.nodes_per_element, 1);
        if self
            .modal_coefficients
            .as_ref()
            .is_none_or(|coeffs| coeffs.shape() != [dim.0, dim.1, dim.2])
        {
            self.modal_coefficients = Some(Array3::zeros(dim));
        }

        let n = topology.nodes_per_element;
        let grid_nodes = self.equispaced_ref_nodes();
        let gll_nodes: Vec<f64> = self.xi_nodes.iter().copied().collect();
        let op = lagrange_transfer_1d(&grid_nodes, &gll_nodes);
        let mut buf = vec![0.0_f64; n];
        let mut scratch = vec![0.0_f64; n];
        let layout = CoefficientLayout::TensorProduct(topology);

        let coeffs = self.modal_coefficients.as_mut().ok_or_else(|| {
            KwaversError::InternalError("DG coefficient allocation failed".to_owned())
        })?;

        for elem in 0..topology.n_elements {
            for node in 0..n {
                let [i, j, k] = topology.grid_index(elem, node);
                buf[node] = field[[i, j, k]];
            }
            apply_separable_transfer(layout, &op, self.n_nodes, &mut buf, &mut scratch);
            for (node, &val) in buf.iter().enumerate() {
                coeffs[[elem, node, 0]] = val;
            }
        }

        self.ensure_rk_workspace(dim);
        self.coefficient_layout = layout;
        Ok(())
    }

    /// Project modal coefficients back to grid
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn project_to_grid(&self, field: &mut Array3<f64>) -> KwaversResult<()> {
        let coeffs = self.modal_coefficients.as_ref().ok_or_else(|| {
            KwaversError::InvalidInput("Modal coefficients not initialized".to_owned())
        })?;

        match self.coefficient_layout {
            CoefficientLayout::TensorProduct(topology) => {
                if coeffs.shape() != [topology.n_elements, topology.nodes_per_element, 1] {
                    return Err(KwaversError::InvalidInput(format!(
                        "project_to_grid tensor coefficient shape {:?} does not match topology ({}, {}, 1)",
                        coeffs.shape(),
                        topology.n_elements,
                        topology.nodes_per_element
                    )));
                }
                if field.shape() != [self.grid.nx, self.grid.ny, self.grid.nz] {
                    return Err(KwaversError::InvalidInput(format!(
                        "project_to_grid field shape {:?} does not match grid ({}, {}, {})",
                        field.shape(),
                        self.grid.nx,
                        self.grid.ny,
                        self.grid.nz
                    )));
                }

                let n = topology.nodes_per_element;
                let grid_nodes = self.equispaced_ref_nodes();
                let gll_nodes: Vec<f64> = self.xi_nodes.iter().copied().collect();
                let op = lagrange_transfer_1d(&gll_nodes, &grid_nodes);
                let mut buf = vec![0.0_f64; n];
                let mut scratch = vec![0.0_f64; n];
                let layout = CoefficientLayout::TensorProduct(topology);

                for elem in 0..topology.n_elements {
                    for node in 0..n {
                        buf[node] = coeffs[[elem, node, 0]];
                    }
                    apply_separable_transfer(layout, &op, self.n_nodes, &mut buf, &mut scratch);
                    for (node, &val) in buf.iter().enumerate() {
                        let [i, j, k] = topology.grid_index(elem, node);
                        field[[i, j, k]] = val;
                    }
                }
            }
            CoefficientLayout::Line1D => {
                let n_elements = coeffs.shape()[0].min(self.grid.nx / self.n_nodes);
                for elem in 0..n_elements {
                    for node in 0..self.n_nodes {
                        field[[elem * self.n_nodes + node, 0, 0]] = coeffs[[elem, node, 0]];
                    }
                }
            }
        }

        Ok(())
    }

    /// Get modal coefficients reference
    #[must_use]
    pub fn modal_coefficients(&self) -> Option<&Array3<f64>> {
        self.modal_coefficients.as_ref()
    }

    /// Get mutable modal coefficients reference
    pub fn modal_coefficients_mut(&mut self) -> Option<&mut Array3<f64>> {
        self.modal_coefficients.as_mut()
    }

    /// Initialize modal coefficients with given dimensions
    pub fn initialize_modal_coefficients(&mut self, n_elements: usize, n_vars: usize) {
        let dim = (n_elements, self.n_nodes, n_vars);
        self.modal_coefficients = Some(Array3::zeros(dim));
        self.coefficient_layout = CoefficientLayout::Line1D;
        self.ensure_rk_workspace(dim);
    }
}
