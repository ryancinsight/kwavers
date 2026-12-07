//! Projection between the tensor DG state and the uniform solver grid.
//!
//! A uniform grid index lands on element `index / n_nodes` at local position
//! `index % n_nodes`, so the GLL basis at that index depends on the local
//! position alone: every element reuses the same `n_nodes` patterns, and every
//! active axis reuses them too, because the quadrature nodes and the local
//! coordinate mapping are the same on all three. The basis is therefore stored
//! once, in one contiguous buffer, and the element is derived arithmetically.
//!
//! The per-node interpolation weights depend on the grid point alone, so one
//! computation serves every variable projected there. Computing them per
//! variable repeated the same `nodes_per_element` products once per output
//! field.
//!
//! The reverse direction uses the mirrored basis: the Lagrange basis of the
//! element's uniform samples evaluated at each GLL node. Both directions are
//! therefore polynomial interpolation of degree `p` between the same two
//! point sets, and each converges at order `p + 1`; copying the sample at the
//! same ordinal position instead would evaluate the field at the wrong
//! physical point, an `O(h)` error at every order.

use super::{validate_tensor_state, ACOUSTIC_PRESSURE_VAR};
use crate::forward::pstd::dg::dg_solver::core::DGSolver;
use crate::forward::pstd::dg::dg_solver::topology::DgTopology;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

/// The local GLL basis evaluated at every uniform-grid position.
///
/// `values[local * n_nodes + node]` is the basis value of `node` at local
/// position `local`. One buffer serves all three axes and every element.
pub(super) struct AxisBasis {
    values: Vec<f64>,
    n_nodes: usize,
}

impl AxisBasis {
    /// Evaluate the basis at each of the `n_nodes` uniform local positions.
    pub(super) fn new(solver: &DGSolver) -> Self {
        let n_nodes = solver.n_nodes;
        let mut values = vec![0.0; n_nodes * n_nodes];
        for (local, row) in values.chunks_exact_mut(n_nodes).enumerate() {
            let xi = local_coordinate(n_nodes, local);
            lagrange_values_into(solver, xi, row);
        }
        Self { values, n_nodes }
    }

    /// The basis value of `axis_node` at a grid index along one axis.
    #[inline]
    pub(super) fn at(&self, index: usize, axis_node: usize) -> f64 {
        self.values[(index % self.n_nodes) * self.n_nodes + axis_node]
    }
}

/// The local uniform-sample basis evaluated at every GLL node.
///
/// `values[node * n_nodes + local]` is the Lagrange basis value of uniform
/// sample `local` at GLL node `node`. One buffer serves all three axes and
/// every element, mirroring [`AxisBasis`].
pub(super) struct UniformAxisBasis {
    values: Vec<f64>,
    n_nodes: usize,
}

impl UniformAxisBasis {
    /// Evaluate the uniform-sample basis at each GLL node.
    pub(super) fn new(solver: &DGSolver) -> Self {
        let n_nodes = solver.n_nodes;
        let uniform_nodes: Vec<f64> = (0..n_nodes)
            .map(|local| local_coordinate(n_nodes, local))
            .collect();
        let mut values = vec![0.0; n_nodes * n_nodes];
        for (node, row) in values.chunks_exact_mut(n_nodes).enumerate() {
            lagrange_basis_values(
                n_nodes,
                |local| uniform_nodes[local],
                solver.xi_nodes[node],
                row,
            );
        }
        Self { values, n_nodes }
    }

    /// The basis value of uniform sample `local` at GLL node `node`.
    #[inline]
    pub(super) fn at(&self, node: usize, local: usize) -> f64 {
        self.values[node * self.n_nodes + local]
    }
}

impl DGSolver {
    /// Project acoustic pressure from tensor DG state to the solver grid by
    /// evaluating the local GLL polynomial at uniform grid coordinates.
    ///
    /// # Errors
    /// Returns an error for state or pressure shape mismatches.
    pub fn project_acoustic_tensor_pressure_to_uniform_grid(
        &self,
        state: &Array3<f64>,
        pressure: &mut Array3<f64>,
    ) -> KwaversResult<()> {
        let topology = validate_tensor_state(self, state, 1.0)?;
        validate_grid_shape(self, "pressure", pressure.shape())?;
        let basis = AxisBasis::new(self);
        let mut weights = Vec::new();
        for i in 0..self.grid.nx {
            for j in 0..self.grid.ny {
                for k in 0..self.grid.nz {
                    let elem = point_weights(topology, &basis, [i, j, k], &mut weights);
                    pressure[[i, j, k]] =
                        interpolate_var(state, elem, &weights, ACOUSTIC_PRESSURE_VAR);
                }
            }
        }
        Ok(())
    }

    /// Project pressure and particle velocity components to uniform grid arrays.
    ///
    /// # Errors
    /// Returns an error for state or output shape mismatches.
    pub fn project_acoustic_tensor_fields_to_uniform_grid(
        &self,
        state: &Array3<f64>,
        pressure: &mut Array3<f64>,
        ux: &mut Array3<f64>,
        uy: &mut Array3<f64>,
        uz: &mut Array3<f64>,
    ) -> KwaversResult<()> {
        let topology = validate_tensor_state(self, state, 1.0)?;
        for (name, dim) in [
            ("pressure", pressure.shape()),
            ("ux", ux.shape()),
            ("uy", uy.shape()),
            ("uz", uz.shape()),
        ] {
            validate_grid_shape(self, name, dim)?;
        }
        let basis = AxisBasis::new(self);
        let mut weights = Vec::new();
        for i in 0..self.grid.nx {
            for j in 0..self.grid.ny {
                for k in 0..self.grid.nz {
                    let index = [i, j, k];
                    // One weight set, four fields: the weights are a property
                    // of the point, not of the variable.
                    let elem = point_weights(topology, &basis, index, &mut weights);
                    pressure[[i, j, k]] =
                        interpolate_var(state, elem, &weights, ACOUSTIC_PRESSURE_VAR);
                    ux[[i, j, k]] = interpolate_var(state, elem, &weights, 1);
                    uy[[i, j, k]] = interpolate_var(state, elem, &weights, 2);
                    uz[[i, j, k]] = interpolate_var(state, elem, &weights, 3);
                }
            }
        }
        Ok(())
    }

    /// Assign grid pressure samples to the tensor acoustic pressure component
    /// by evaluating each element's uniform-sample interpolant at its GLL
    /// nodes.
    ///
    /// Velocity components are preserved so repeated `run` calls on the
    /// simulation adapter continue the acoustic state instead of resetting it.
    ///
    /// # Errors
    /// Returns an error for state or pressure shape mismatches.
    pub fn assign_acoustic_tensor_pressure_from_grid(
        &self,
        pressure: &Array3<f64>,
        state: &mut Array3<f64>,
    ) -> KwaversResult<()> {
        let topology = validate_tensor_state(self, state, 1.0)?;
        validate_grid_shape(self, "pressure", pressure.shape())?;
        let basis = UniformAxisBasis::new(self);
        for elem in 0..topology.n_elements {
            let elem_coords = topology.element_coords(elem);
            for node in 0..topology.nodes_per_element {
                let node_coords = topology.node_coords(node);
                let mut value = 0.0;
                for sample in 0..topology.nodes_per_element {
                    let sample_coords = topology.node_coords(sample);
                    let mut weight = 1.0;
                    let mut index = [0_usize; 3];
                    for axis in 0..3 {
                        if topology.active_axes[axis] {
                            weight *= basis.at(node_coords[axis], sample_coords[axis]);
                            index[axis] =
                                elem_coords[axis] * topology.n_nodes + sample_coords[axis];
                        }
                    }
                    value += weight * pressure[[index[0], index[1], index[2]]];
                }
                state[[elem, node, ACOUSTIC_PRESSURE_VAR]] = value;
            }
        }
        Ok(())
    }
}

/// The element a uniform grid point lands in.
#[inline]
pub(super) fn point_element_of(topology: DgTopology, index: [usize; 3]) -> usize {
    let n_nodes = topology.n_nodes;
    topology.element_index([index[0] / n_nodes, index[1] / n_nodes, index[2] / n_nodes])
}

/// Fill `weights` with the per-node interpolation weights for one grid point,
/// and return the element the point lands in.
///
/// `weights` is caller scratch: the projection reuses it across the whole grid,
/// so the inner loop allocates nothing.
fn point_weights(
    topology: DgTopology,
    basis: &AxisBasis,
    index: [usize; 3],
    weights: &mut Vec<f64>,
) -> usize {
    weights.clear();
    for node in 0..topology.nodes_per_element {
        let coords = topology.node_coords(node);
        let mut weight = 1.0;
        for axis in 0..3 {
            if topology.active_axes[axis] {
                weight *= basis.at(index[axis], coords[axis]);
            }
        }
        weights.push(weight);
    }
    point_element_of(topology, index)
}

/// The weighted sum of one variable over an element's nodes.
#[inline]
fn interpolate_var(state: &Array3<f64>, elem: usize, weights: &[f64], var: usize) -> f64 {
    weights
        .iter()
        .enumerate()
        .map(|(node, weight)| weight * state[[elem, node, var]])
        .sum()
}

/// The local coordinate of `local` in the reference element `[-1, 1]`.
#[inline]
fn local_coordinate(n_nodes: usize, local: usize) -> f64 {
    (local as f64 / n_nodes as f64).mul_add(2.0, -1.0)
}

/// Evaluate the Lagrange basis at `xi` into `out`.
fn lagrange_values_into(solver: &DGSolver, xi: f64, out: &mut [f64]) {
    lagrange_basis_values(out.len(), |node| solver.xi_nodes[node], xi, out);
}

/// Evaluate the Lagrange basis of a point set at `x` into `out`, where
/// `node_at` returns the coordinate of point `node`.
fn lagrange_basis_values(n_points: usize, node_at: impl Fn(usize) -> f64, x: f64, out: &mut [f64]) {
    for (node, slot) in out.iter_mut().enumerate() {
        let x_node = node_at(node);
        let mut basis = 1.0;
        for other in 0..n_points {
            if other != node {
                basis *= (x - node_at(other)) / (x_node - node_at(other));
            }
        }
        *slot = basis;
    }
}

fn validate_grid_shape(solver: &DGSolver, name: &str, dim: [usize; 3]) -> KwaversResult<()> {
    let expected = [solver.grid.nx, solver.grid.ny, solver.grid.nz];
    if dim != expected {
        return Err(KwaversError::InvalidInput(format!(
            "DG acoustic {name} grid shape {dim:?} does not match {expected:?}"
        )));
    }
    Ok(())
}

/// Reject a uniform grid index outside the grid, or a nonzero index on an
/// inactive axis.
pub(super) fn validate_uniform_index(
    solver: &DGSolver,
    topology: DgTopology,
    index: [usize; 3],
) -> KwaversResult<()> {
    let dims = [solver.grid.nx, solver.grid.ny, solver.grid.nz];
    for axis in 0..3 {
        if index[axis] >= dims[axis] {
            return Err(KwaversError::InvalidInput(format!(
                "DG acoustic uniform index {} exceeds axis {axis} dimension {}",
                index[axis], dims[axis]
            )));
        }
        if !topology.active_axes[axis] && index[axis] != 0 {
            return Err(KwaversError::InvalidInput(format!(
                "DG acoustic inactive axis {axis} requires index 0, got {}",
                index[axis]
            )));
        }
    }
    Ok(())
}
