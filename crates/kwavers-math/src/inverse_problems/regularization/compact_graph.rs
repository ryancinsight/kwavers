//! A [`GridGraph`]'s free voxels compacted to their own index space, for
//! solvers whose unknowns are only the active voxels (masked Tikhonov-H¹
//! PCG, speed-of-sound shift imaging).

use super::grid_graph::{GridGraph, BACKWARD_SHIFT, FORWARD_MASK};
use eunomia::RealField;

/// The weighted graph Laplacian `L = DᵀD` of a grid graph restricted to its
/// free voxels, numbered `0..len()` in row-major order: for each free voxel
/// its free neighbours (backward edges, then forward edges, each in stencil
/// order) with the coefficients `s_d²`.
///
/// `xᵀLx = Σ_{edges (i,j)} s_d²(x_i − x_j)² ≥ 0` (Chung 1997, *Spectral
/// Graph Theory*, §1.2): each undirected edge appears once in each of its
/// two rows.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactGridGraph {
    voxels: Vec<usize>,
    row_start: Vec<usize>,
    neighbours: Vec<usize>,
    coefficients: Vec<f64>,
}

impl<const N: usize> GridGraph<N> {
    /// The Laplacian of this graph on its free voxels, in compact numbering.
    #[must_use]
    pub fn compact(&self) -> CompactGridGraph {
        let mut compact_index = vec![usize::MAX; self.len()];
        let voxels: Vec<usize> = (0..self.len()).filter(|&v| !self.is_frozen(v)).collect();
        for (index, &voxel) in voxels.iter().enumerate() {
            compact_index[voxel] = index;
        }
        let mut row_start = Vec::with_capacity(voxels.len() + 1);
        let mut neighbours = Vec::new();
        let mut coefficients = Vec::new();
        row_start.push(0);
        for &voxel in &voxels {
            let bits = self.edge_bits()[voxel];
            for forward in [false, true] {
                let mut edges = if forward {
                    bits & FORWARD_MASK
                } else {
                    (bits >> BACKWARD_SHIFT) & FORWARD_MASK
                };
                while edges != 0 {
                    let d = edges.trailing_zeros() as usize;
                    edges &= edges - 1;
                    if let Some(next) = self.neighbour(voxel, d, forward) {
                        let scale = self.directions()[d].scale;
                        neighbours.push(compact_index[next]);
                        coefficients.push(scale * scale);
                    }
                }
            }
            row_start.push(neighbours.len());
        }
        CompactGridGraph {
            voxels,
            row_start,
            neighbours,
            coefficients,
        }
    }
}

impl CompactGridGraph {
    /// Number of free voxels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.voxels.len()
    }

    /// Whether there are no free voxels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.voxels.is_empty()
    }

    /// Row-major grid index of each compact voxel.
    #[must_use]
    pub fn voxels(&self) -> &[usize] {
        &self.voxels
    }

    /// `out = L·values` on the compact voxels: `(Σ_j c_j)·x_i − Σ_j c_j x_j`.
    ///
    /// # Panics
    /// Panics if `values` or `out` does not have one entry per free voxel.
    pub fn laplacian_into<T: RealField>(&self, values: &[T], out: &mut [T]) {
        assert_eq!(
            values.len(),
            self.len(),
            "compact Laplacian input length differs"
        );
        assert_eq!(
            out.len(),
            self.len(),
            "compact Laplacian output length differs"
        );
        for (row, value) in out.iter_mut().enumerate() {
            let range = self.row_start[row]..self.row_start[row + 1];
            let mut degree = T::ZERO;
            let mut sum = T::ZERO;
            for (&neighbour, &coefficient) in self.neighbours[range.clone()]
                .iter()
                .zip(&self.coefficients[range])
            {
                let coefficient = T::from_f64(coefficient);
                degree += coefficient;
                sum += coefficient * values[neighbour];
            }
            *value = degree * values[row] - sum;
        }
    }
}
