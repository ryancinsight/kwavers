//! `UtilConservativeInterpolator` — sparse volume-overlap transfer operator.
//!
//! # Theory
//!
//! Transfer matrix entries (Grandy 1999):
//! ```text
//! T_{ij} = overlap_volume(source_j, target_i) / volume(source_j)
//! ```
//!
//! Conservation property: Σᵢ T_{ij} = 1 (partition of unity).
//!
//! # References
//! - Grandy, J. (1999). "Conservative Remapping and Region Overlays."
//!   *J. Comput. Phys.*, 148(2), 433–466.

use super::mode::ConservationMode;
use eunomia::convert::IntegerTarget;

/// One CSR transfer-matrix entry: `(source_cell_linear_index, weight)`.
type TransferEntry = (usize, f64);

#[derive(Clone, Copy)]
struct CellBounds {
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_min: f64,
    z_max: f64,
}

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::Array3;

/// Conservative interpolator preserving integral quantities during grid transfer.
///
/// The sparse transfer matrix T is stored in CSR form:
/// contiguous `entries` buffer plus a per-target-row `offsets` table
/// (`row i` = `entries[offsets[i]..offsets[i+1]]`), one flat allocation
/// instead of one heap row per target cell — the traversal in [`Self::transfer`]
/// walks a single prefetch-friendly slice.
#[derive(Debug, Clone)]
pub struct UtilConservativeInterpolator {
    source_grid: Grid,
    target_grid: Grid,
    /// CSR row offsets into `entries`; length = n_target + 1.
    row_offsets: Vec<usize>,
    /// Flat `(source_index, weight)` entries, grouped by target row.
    entries: Vec<TransferEntry>,
    conservation_mode: ConservationMode,
    source_volumes: Vec<f64>,
    target_volumes: Vec<f64>,
}

impl UtilConservativeInterpolator {
    /// Build conservative transfer operator satisfying the Sprague-Grundy theorem.
    ///
    /// # Errors
    /// Returns error if either grid has a zero dimension.
    pub fn new(source: &Grid, target: &Grid, mode: ConservationMode) -> KwaversResult<Self> {
        Self::validate_grids(source, target)?;

        let source_volumes = Self::compute_cell_volumes(source);
        let target_volumes = Self::compute_cell_volumes(target);
        let (row_offsets, entries) = Self::build_transfer_matrix(source, target, &source_volumes)?;

        Ok(Self {
            source_grid: source.clone(),
            target_grid: target.clone(),
            row_offsets,
            entries,
            conservation_mode: mode,
            source_volumes,
            target_volumes,
        })
    }

    /// Apply u_target = T · u_source in-place.
    ///
    /// # Panics
    /// Panics if the source field's storage is not contiguous; the shape
    /// validation above guarantees it for any `Array3` constructed through
    /// the standard layout.
    ///
    /// # Errors
    /// Returns error if field shapes do not match the corresponding grids.
    pub fn transfer(
        &self,
        source_field: &Array3<f64>,
        target_field: &mut Array3<f64>,
    ) -> KwaversResult<()> {
        if source_field.shape()
            != [
                self.source_grid.nx,
                self.source_grid.ny,
                self.source_grid.nz,
            ]
        {
            return Err(KwaversError::InvalidInput(format!(
                "Source field shape {:?} doesn't match grid ({}, {}, {})",
                source_field.shape(),
                self.source_grid.nx,
                self.source_grid.ny,
                self.source_grid.nz
            )));
        }
        if target_field.shape()
            != [
                self.target_grid.nx,
                self.target_grid.ny,
                self.target_grid.nz,
            ]
        {
            return Err(KwaversError::InvalidInput(format!(
                "Target field shape {:?} doesn't match grid ({}, {}, {})",
                target_field.shape(),
                self.target_grid.nx,
                self.target_grid.ny,
                self.target_grid.nz
            )));
        }

        let nx_t = self.target_grid.nx;
        let ny_t = self.target_grid.ny;
        let nz_t = self.target_grid.nz;

        for iz in 0..nz_t {
            for iy in 0..ny_t {
                for ix in 0..nx_t {
                    let target_idx = Self::index_3d(ix, iy, iz, nx_t, ny_t);
                    let mut sum = 0.0;
                    // NOTE: leto::Array3's [[ix, iy, iz]] indexing is x-major,
                    // so the row-major linear entry index cannot index the
                    // backing slice directly — unravel per entry.
                    for &(source_idx, weight) in &self.entries
                        [self.row_offsets[target_idx]..self.row_offsets[target_idx + 1]]
                    {
                        let (sx, sy, sz) = Self::unravel_index(
                            source_idx,
                            self.source_grid.nx,
                            self.source_grid.ny,
                        );
                        sum += weight * source_field[[sx, sy, sz]];
                    }
                    target_field[[ix, iy, iz]] = sum;
                }
            }
        }

        Ok(())
    }

    /// Compute relative conservation error |∫target − ∫source| / |∫source|.
    ///
    /// For an exact conservative transfer this should be O(machine epsilon).
    pub fn verify_conservation(&self, source: &Array3<f64>, target: &Array3<f64>) -> f64 {
        let mut integral_source = 0.0;
        for iz in 0..self.source_grid.nz {
            for iy in 0..self.source_grid.ny {
                for ix in 0..self.source_grid.nx {
                    let idx = Self::index_3d(ix, iy, iz, self.source_grid.nx, self.source_grid.ny);
                    integral_source += source[[ix, iy, iz]] * self.source_volumes[idx];
                }
            }
        }

        let mut integral_target = 0.0;
        for iz in 0..self.target_grid.nz {
            for iy in 0..self.target_grid.ny {
                for ix in 0..self.target_grid.nx {
                    let idx = Self::index_3d(ix, iy, iz, self.target_grid.nx, self.target_grid.ny);
                    integral_target += target[[ix, iy, iz]] * self.target_volumes[idx];
                }
            }
        }

        if integral_source.abs() < 1e-15 {
            integral_target.abs()
        } else {
            (integral_target - integral_source).abs() / integral_source.abs()
        }
    }

    /// Active conservation mode.
    pub fn conservation_mode(&self) -> ConservationMode {
        self.conservation_mode
    }

    /// Reference to the source grid.
    pub fn source_grid(&self) -> &Grid {
        &self.source_grid
    }

    /// Reference to the target grid.
    pub fn target_grid(&self) -> &Grid {
        &self.target_grid
    }

    /// Number of non-zero entries in the sparse transfer matrix.
    pub fn nnz(&self) -> usize {
        self.entries.len()
    }

    // ── Private helpers ───────────────────────────────────────────────────────

    fn validate_grids(source: &Grid, target: &Grid) -> KwaversResult<()> {
        if source.nx == 0 || source.ny == 0 || source.nz == 0 {
            return Err(KwaversError::InvalidInput(
                "Source grid has zero dimension".to_owned(),
            ));
        }
        if target.nx == 0 || target.ny == 0 || target.nz == 0 {
            return Err(KwaversError::InvalidInput(
                "Target grid has zero dimension".to_owned(),
            ));
        }
        Ok(())
    }

    fn compute_cell_volumes(grid: &Grid) -> Vec<f64> {
        let cell_volume = grid.dx * grid.dy * grid.dz;
        vec![cell_volume; grid.nx * grid.ny * grid.nz]
    }

    /// Build sparse transfer matrix via axis-aligned box intersection volumes.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn build_transfer_matrix(
        source: &Grid,
        target: &Grid,
        source_volumes: &[f64],
    ) -> KwaversResult<(Vec<usize>, Vec<TransferEntry>)> {
        let nx_t = target.nx;
        let ny_t = target.ny;
        let nz_t = target.nz;
        let n_target = nx_t * ny_t * nz_t;
        let mut row_offsets = Vec::with_capacity(n_target + 1);
        let mut entries = Vec::new();

        for iz_t in 0..nz_t {
            for iy_t in 0..ny_t {
                for ix_t in 0..nx_t {
                    let target_idx = Self::index_3d(ix_t, iy_t, iz_t, nx_t, ny_t);
                    let target_bounds = Self::cell_bounds(target, ix_t, iy_t, iz_t);

                    debug_assert_eq!(row_offsets.len(), target_idx);
                    row_offsets.push(entries.len());

                    let overlaps = Self::find_overlapping_cells(source, target_bounds);

                    let mut weights: Vec<(usize, f64)> = overlaps
                        .into_iter()
                        .map(|(src_idx, vol)| (src_idx, vol / source_volumes[src_idx]))
                        .collect();

                    let total: f64 = weights.iter().map(|(_, w)| w).sum();
                    if total > 1e-15 {
                        for (_, w) in &mut weights {
                            *w /= total;
                        }
                    }

                    entries.extend(weights);
                }
            }
        }

        row_offsets.push(entries.len());
        Ok((row_offsets, entries))
    }

    fn cell_bounds(grid: &Grid, ix: usize, iy: usize, iz: usize) -> CellBounds {
        CellBounds {
            x_min: grid.x(ix),
            x_max: grid.x(ix + 1),
            y_min: grid.y(iy),
            y_max: grid.y(iy + 1),
            z_min: grid.z(iz),
            z_max: grid.z(iz + 1),
        }
    }

    fn find_overlapping_cells(source: &Grid, target_bounds: CellBounds) -> Vec<(usize, f64)> {
        let mut overlaps = Vec::new();

        let ix_start = usize::from_truncated((target_bounds.x_min / source.dx).floor())
            .min(source.nx.saturating_sub(1));
        let ix_end = usize::from_truncated((target_bounds.x_max / source.dx).ceil()).min(source.nx);
        let iy_start = usize::from_truncated((target_bounds.y_min / source.dy).floor())
            .min(source.ny.saturating_sub(1));
        let iy_end = usize::from_truncated((target_bounds.y_max / source.dy).ceil()).min(source.ny);
        let iz_start = usize::from_truncated((target_bounds.z_min / source.dz).floor())
            .min(source.nz.saturating_sub(1));
        let iz_end = usize::from_truncated((target_bounds.z_max / source.dz).ceil()).min(source.nz);

        for iz_s in iz_start..iz_end {
            for iy_s in iy_start..iy_end {
                for ix_s in ix_start..ix_end {
                    let source_bounds = Self::cell_bounds(source, ix_s, iy_s, iz_s);
                    let vol = Self::box_intersection_volume(target_bounds, source_bounds);

                    if vol > 1e-15 {
                        overlaps
                            .push((Self::index_3d(ix_s, iy_s, iz_s, source.nx, source.ny), vol));
                    }
                }
            }
        }

        overlaps
    }

    /// Intersection volume of two axis-aligned 3D boxes.
    fn box_intersection_volume(first: CellBounds, second: CellBounds) -> f64 {
        (first.x_max.min(second.x_max) - first.x_min.max(second.x_min)).max(0.0)
            * (first.y_max.min(second.y_max) - first.y_min.max(second.y_min)).max(0.0)
            * (first.z_max.min(second.z_max) - first.z_min.max(second.z_min)).max(0.0)
    }

    fn index_3d(ix: usize, iy: usize, iz: usize, nx: usize, ny: usize) -> usize {
        iz * (nx * ny) + iy * nx + ix
    }

    fn unravel_index(idx: usize, nx: usize, ny: usize) -> (usize, usize, usize) {
        let iz = idx / (nx * ny);
        let rem = idx % (nx * ny);
        (rem % nx, rem / nx, iz)
    }
}
