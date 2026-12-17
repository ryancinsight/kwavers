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
    /// Cubic interpolation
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
        let [nx, ny, nz] = coarse.shape();
        let mut fine = Array3::zeros((nx * 2, ny * 2, nz * 2));

        match self.scheme {
            AmrInterpolationScheme::Linear => Self::linear_prolongation(coarse, &mut fine),
            AmrInterpolationScheme::Cubic => Self::cubic_prolongation(coarse, &mut fine),
            AmrInterpolationScheme::Conservative => {
                Self::conservative_prolongation(coarse, &mut fine)
            }
        }

        fine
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

    /// Linear prolongation (injection with linear interpolation)
    fn linear_prolongation(coarse: &Array3<f64>, fine: &mut Array3<f64>) {
        let [nx, ny, nz] = coarse.shape();

        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let val = coarse[[i, j, k]];

                    // Direct injection
                    fine[[2 * i, 2 * j, 2 * k]] = val;

                    // Linear interpolation for other points
                    if i < nx - 1 {
                        fine[[2 * i + 1, 2 * j, 2 * k]] = 0.5 * (val + coarse[[i + 1, j, k]]);
                    }
                    if j < ny - 1 {
                        fine[[2 * i, 2 * j + 1, 2 * k]] = 0.5 * (val + coarse[[i, j + 1, k]]);
                    }
                    if k < nz - 1 {
                        fine[[2 * i, 2 * j, 2 * k + 1]] = 0.5 * (val + coarse[[i, j, k + 1]]);
                    }

                    // Trilinear for interior points
                    if i < nx - 1 && j < ny - 1 && k < nz - 1 {
                        fine[[2 * i + 1, 2 * j + 1, 2 * k + 1]] = 0.125
                            * (coarse[[i, j, k]]
                                + coarse[[i + 1, j, k]]
                                + coarse[[i, j + 1, k]]
                                + coarse[[i + 1, j + 1, k]]
                                + coarse[[i, j, k + 1]]
                                + coarse[[i + 1, j, k + 1]]
                                + coarse[[i, j + 1, k + 1]]
                                + coarse[[i + 1, j + 1, k + 1]]);
                    }
                }
            }
        }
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
    fn cubic_prolongation(coarse: &Array3<f64>, fine: &mut Array3<f64>) {
        // Use linear prolongation - sufficient for 2:1 refinement ratios
        Self::linear_prolongation(coarse, fine);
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
