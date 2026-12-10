//! Trap equilibria of the Gor'kov potential: located minima, the
//! stiffness tensor at each, and the stability classification.

use super::numerics::{parabolic_offset, symmetric_eigenvalues};
use super::GorkovField;

/// A located trap equilibrium: a local minimum of the Gor'kov
/// potential, with the trap stiffness tensor there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrapEquilibrium {
    /// Equilibrium position [m], parabolically refined off the grid
    /// minimum (each component within one voxel of it).
    pub position_m: [f64; 3],
    /// Potential at the grid minimum [J].
    pub potential: f64,
    /// Stiffness tensor `K = ∇∇U` [N/m] at the equilibrium voxel,
    /// `K[i][j] = ∂²U/∂xᵢ∂xⱼ = −∂Fᵢ/∂xⱼ`.
    pub stiffness: [[f64; 3]; 3],
    /// Eigenvalues of `stiffness`, ascending [N/m].
    pub principal_stiffness: [f64; 3],
    /// True iff `stiffness` is positive definite — the equilibrium
    /// restores against displacement along every axis.
    pub stable: bool,
}

impl GorkovField {
    /// Located trap equilibria: the local minima of `U` over the
    /// grid interior, sorted by ascending potential, each with its
    /// stiffness tensor. An equilibrium is a genuine trap only where
    /// [`TrapEquilibrium::stable`] holds; minima that are saddles of
    /// the full 3D potential (restoring along some axes only) are
    /// returned with `stable == false`, not hidden.
    #[must_use]
    pub fn equilibria(&self) -> Vec<TrapEquilibrium> {
        let shape = self.potential.shape();
        let u = &self.potential;
        let mut found = Vec::new();
        for i in 1..shape[0] - 1 {
            for j in 1..shape[1] - 1 {
                for k in 1..shape[2] - 1 {
                    let centre = u[[i, j, k]];
                    let is_minimum = centre <= u[[i - 1, j, k]]
                        && centre <= u[[i + 1, j, k]]
                        && centre <= u[[i, j - 1, k]]
                        && centre <= u[[i, j + 1, k]]
                        && centre <= u[[i, j, k - 1]]
                        && centre <= u[[i, j, k + 1]]
                        && (centre < u[[i - 1, j, k]]
                            || centre < u[[i + 1, j, k]]
                            || centre < u[[i, j - 1, k]]
                            || centre < u[[i, j + 1, k]]
                            || centre < u[[i, j, k - 1]]
                            || centre < u[[i, j, k + 1]]);
                    if !is_minimum {
                        continue;
                    }
                    let idx = [i, j, k];
                    let mut position_m = [0.0; 3];
                    for axis in 0..3 {
                        let mut lo = idx;
                        let mut hi = idx;
                        lo[axis] -= 1;
                        hi[axis] += 1;
                        let delta = parabolic_offset(
                            u[[lo[0], lo[1], lo[2]]],
                            centre,
                            u[[hi[0], hi[1], hi[2]]],
                        );
                        position_m[axis] = (idx[axis] as f64 + delta) * self.spacing_m[axis];
                    }
                    let stiffness = self.stiffness_at(idx);
                    let principal_stiffness = symmetric_eigenvalues(stiffness);
                    found.push(TrapEquilibrium {
                        position_m,
                        potential: centre,
                        stiffness,
                        principal_stiffness,
                        stable: principal_stiffness[0] > 0.0,
                    });
                }
            }
        }
        found.sort_by(|a, b| a.potential.total_cmp(&b.potential));
        found
    }

    /// Stiffness tensor `K = −∇F` at a grid voxel, by central
    /// differences of the force field.
    fn stiffness_at(&self, idx: [usize; 3]) -> [[f64; 3]; 3] {
        let mut stiffness = [[0.0; 3]; 3];
        for (component, row) in stiffness.iter_mut().enumerate() {
            for axis in 0..3 {
                let mut lo = idx;
                let mut hi = idx;
                lo[axis] -= 1;
                hi[axis] += 1;
                let f = &self.force[component];
                row[axis] = -(f[[hi[0], hi[1], hi[2]]] - f[[lo[0], lo[1], lo[2]]])
                    / (2.0 * self.spacing_m[axis]);
            }
        }
        // Symmetrise: K is a Hessian, so any antisymmetric part is
        // stencil noise from differencing an already-differenced field.
        for a in 0..3 {
            for b in (a + 1)..3 {
                let mean = 0.5 * (stiffness[a][b] + stiffness[b][a]);
                stiffness[a][b] = mean;
                stiffness[b][a] = mean;
            }
        }
        stiffness
    }
}
