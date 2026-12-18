//! Interpolation schemes for mesh refinement

use super::octree::Octree;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Bounds;
use leto::Array3;

/// Interpolation scheme for refinement/coarsening
#[derive(Debug, Clone, Copy)]
pub enum AmrInterpolationScheme {
    /// Linear interpolation
    Linear,
    /// Cubic interpolation (not implemented yet).
    ///
    /// Currently identical to [`AmrInterpolationScheme::Linear`]: prolongation
    /// is the cell-centred trilinear operator and restriction is the 2×2×2
    /// average, so a cubic field is not reproduced.
    Cubic,
    /// Conservative interpolation
    Conservative,
}

/// Conservative interpolator for AMR
#[derive(Debug)]
pub struct AmrConservativeInterpolator {
    scheme: AmrInterpolationScheme,
}

impl Default for AmrConservativeInterpolator {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrConservativeInterpolator {
    /// Create a new conservative interpolator
    #[must_use]
    pub fn new() -> Self {
        Self {
            scheme: AmrInterpolationScheme::Conservative,
        }
    }

    /// Interpolate field to refined mesh using octree structure
    ///
    /// Traverses the octree and, for every refined node's child, prolongates
    /// the coarse cells that the child covers to the child's (2×) level and
    /// restricts the patch back onto those same coarse cells. The returned
    /// field stays on the base lattice of `field`.
    ///
    /// This is not yet the coarse–fine synchronisation of Berger & Colella
    /// (1989) §3, which replaces a covered coarse cell with the average of
    /// its *evolved* fine cells: no fine-level data is stored yet
    /// (kwavers#1405). The only scheme a constructor sets is
    /// [`AmrInterpolationScheme::Conservative`], whose restriction inverts
    /// its prolongation, so the result equals `field` until fine-level
    /// storage exists.
    ///
    /// A child's bounds are mapped onto the lattice relative to the octree
    /// root ([`kwavers_grid::Bounds::cell_index_ranges`], kwavers#1405), so
    /// every child addresses its own sub-block; no prolongated patch is
    /// written back at coarse spacing.
    ///
    /// References:
    /// - Berger & Colella (1989): "Local adaptive mesh refinement for shock hydrodynamics"
    /// - Berger & Oliger (1984): "Adaptive mesh refinement for hyperbolic PDEs"
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn interpolate_to_refined(
        &self,
        octree: &Octree,
        field: &Array3<f64>,
    ) -> KwaversResult<Array3<f64>> {
        let mut refined_field = field.clone();
        self.interpolate_node(octree.root(), octree.bounds(), field, &mut refined_field)?;
        Ok(refined_field)
    }

    /// Recursively prolongate and restrict the coarse cells under each refined child.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn interpolate_node(
        &self,
        node: &super::octree::OctreeNode,
        domain: &Bounds,
        coarse_field: &Array3<f64>,
        refined_field: &mut Array3<f64>,
    ) -> KwaversResult<()> {
        let Some(ref children) = node.children else {
            return Ok(());
        };
        for child in children.iter() {
            let Some([xs, ys, zs]) = domain.cell_index_ranges(&child.bounds, coarse_field.shape())
            else {
                return Ok(());
            };
            if !(xs.is_empty() || ys.is_empty() || zs.is_empty()) {
                let coarse_region = coarse_field
                    .slice(&[
                        (xs.start, xs.end, 1),
                        (ys.start, ys.end, 1),
                        (zs.start, zs.end, 1),
                    ])
                    .map_err(|e| {
                        KwaversError::InvalidInput(format!(
                            "AMR child sub-block outside field: {e}"
                        ))
                    })?
                    .to_contiguous();
                let synchronised = self.restrict(&self.prolongate(&coarse_region));
                for (ri, i) in xs.clone().enumerate() {
                    for (rj, j) in ys.clone().enumerate() {
                        for (rk, k) in zs.clone().enumerate() {
                            refined_field[[i, j, k]] = synchronised[[ri, rj, rk]];
                        }
                    }
                }
            }
            self.interpolate_node(child, domain, coarse_field, refined_field)?;
        }
        Ok(())
    }

    /// Prolongation: coarse to fine
    #[must_use]
    pub fn prolongate(&self, coarse: &Array3<f64>) -> Array3<f64> {
        match self.scheme {
            AmrInterpolationScheme::Linear => Self::linear_prolongation(coarse),
            AmrInterpolationScheme::Cubic => Self::cubic_prolongation(coarse),
            AmrInterpolationScheme::Conservative => {
                let [nx, ny, nz] = coarse.shape();
                let mut fine = Array3::zeros((nx * 2, ny * 2, nz * 2));
                Self::conservative_prolongation(coarse, &mut fine);
                fine
            }
        }
    }

    /// Restriction: fine to coarse
    #[must_use]
    pub fn restrict(&self, fine: &Array3<f64>) -> Array3<f64> {
        let [nx, ny, nz] = fine.shape();
        let mut coarse = Array3::zeros((nx / 2, ny / 2, nz / 2));

        match self.scheme {
            AmrInterpolationScheme::Linear => Self::linear_restriction(fine, &mut coarse),
            AmrInterpolationScheme::Cubic => Self::cubic_restriction(fine, &mut coarse),
            AmrInterpolationScheme::Conservative => {
                Self::conservative_restriction(fine, &mut coarse)
            }
        }

        coarse
    }

    /// Cell-centred trilinear prolongation by 2 along every axis (kwavers#1868).
    ///
    /// The AMR lattice is cell-centred: `Bounds::cell_index_ranges` maps a
    /// child onto `n` cells, restriction averages 2×2×2 blocks and
    /// `Conservative` injects one value into all eight children. In coarse
    /// index units, coarse cell `i` is centred at `i` and its two children
    /// along an axis, fine cells `2i` and `2i + 1`, are centred at `i − ¼`
    /// and `i + ¼`. The 1-D operator gives them `¾·c_i + ¼·c_{i−1}` and
    /// `¾·c_i + ¼·c_{i+1}` (Trottenberg, Oosterlee & Schüller, *Multigrid*,
    /// 2001, §2.8.4, multigrid components for cell-centred discretisations;
    /// Wesseling, *An Introduction to Multigrid Methods*, 1992, ch. 5), and the 3-D operator
    /// is its tensor product, with weights 27/64, 9/64, 3/64 and 1/64.
    ///
    /// At both ends of an axis the missing neighbour is linearly extrapolated
    /// (`c_{−1} = 2c_0 − c_1`), so affine fields are reproduced at every fine
    /// cell centre and the 2×2×2 average of the children of a cell returns
    /// that cell's value for affine fields. An axis with one cell carries no
    /// slope and is copied.
    fn linear_prolongation(coarse: &Array3<f64>) -> Array3<f64> {
        let along_x = Self::linear_prolongation_along(coarse, 0);
        let along_xy = Self::linear_prolongation_along(&along_x, 1);
        Self::linear_prolongation_along(&along_xy, 2)
    }

    /// 1-D cell-centred linear prolongation by 2 along `axis`, leaving the
    /// other axes as is.
    fn linear_prolongation_along(source: &Array3<f64>, axis: usize) -> Array3<f64> {
        let shape = source.shape();
        let n = shape[axis];
        let mut fine_shape = shape;
        fine_shape[axis] = 2 * n;
        Array3::from_shape_fn(fine_shape, |index| {
            let cell = |coarse_index: usize| {
                let mut at = index;
                at[axis] = coarse_index;
                source[at]
            };
            let i = index[axis] / 2;
            let centre = cell(i);
            if n == 1 {
                return centre;
            }
            // Neighbour on the child's side, linearly extrapolated past an end.
            let neighbour = if index[axis] % 2 == 0 {
                if i == 0 {
                    2.0_f64.mul_add(centre, -cell(1))
                } else {
                    cell(i - 1)
                }
            } else if i + 1 < n {
                cell(i + 1)
            } else {
                2.0_f64.mul_add(centre, -cell(i - 1))
            };
            0.75_f64.mul_add(centre, 0.25 * neighbour)
        })
    }

    /// Conservative prolongation (preserves integral)
    fn conservative_prolongation(coarse: &Array3<f64>, fine: &mut Array3<f64>) {
        let [nx, ny, nz] = coarse.shape();

        // Each coarse cell is divided into 8 fine cells
        // The value is distributed equally to preserve the integral
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let val = coarse[[i, j, k]];

                    // Distribute value to 8 fine cells
                    for di in 0..2 {
                        for dj in 0..2 {
                            for dk in 0..2 {
                                let fi = 2 * i + di;
                                let fj = 2 * j + dj;
                                let fk = 2 * k + dk;

                                if fi < fine.shape()[0]
                                    && fj < fine.shape()[1]
                                    && fk < fine.shape()[2]
                                {
                                    fine[[fi, fj, fk]] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Cubic prolongation (higher-order interpolation)
    ///
    /// Currently uses linear interpolation as cubic spline interpolation requires
    /// solving tridiagonal systems for each dimension which adds computational complexity.
    /// Linear interpolation is second-order accurate which is sufficient for AMR
    /// applications where the refinement factor is typically 2:1.
    ///
    /// Full cubic implementation deferred to Sprint 122+ pending performance requirements.
    fn cubic_prolongation(coarse: &Array3<f64>) -> Array3<f64> {
        // Use linear prolongation - sufficient for 2:1 refinement ratios
        Self::linear_prolongation(coarse)
    }

    /// Linear restriction (averaging)
    fn linear_restriction(fine: &Array3<f64>, coarse: &mut Array3<f64>) {
        let [nx, ny, nz] = coarse.shape();

        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    // Average 8 fine cells to get coarse value
                    let mut sum = 0.0;
                    let mut count = 0;

                    for di in 0..2 {
                        for dj in 0..2 {
                            for dk in 0..2 {
                                let fi = 2 * i + di;
                                let fj = 2 * j + dj;
                                let fk = 2 * k + dk;

                                if fi < fine.shape()[0]
                                    && fj < fine.shape()[1]
                                    && fk < fine.shape()[2]
                                {
                                    sum += fine[[fi, fj, fk]];
                                    count += 1;
                                }
                            }
                        }
                    }

                    if count > 0 {
                        coarse[[i, j, k]] = sum / f64::from(count);
                    }
                }
            }
        }
    }

    /// Conservative restriction (volume-weighted averaging)
    fn conservative_restriction(fine: &Array3<f64>, coarse: &mut Array3<f64>) {
        // Same as linear for uniform grids
        // Would differ for non-uniform grids
        Self::linear_restriction(fine, coarse);
    }

    /// Cubic restriction
    ///
    /// Currently uses linear restriction for computational efficiency.
    /// Cubic restriction would require weighted averaging with cubic kernel support
    /// which is rarely needed in practice as simple averaging is conservative.
    fn cubic_restriction(fine: &Array3<f64>, coarse: &mut Array3<f64>) {
        // Linear restriction is sufficient for most AMR applications
        Self::linear_restriction(fine, coarse);
    }
}

#[cfg(test)]
#[path = "interpolation_tests.rs"]
mod tests;
