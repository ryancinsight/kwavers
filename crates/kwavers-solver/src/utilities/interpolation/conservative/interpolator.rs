//! Separable conservative transfer of cell averages on uniform Cartesian grids.

use super::mode::ConservationMode;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::{Array3, ArrayView3};

/// One sparse row per target interval. Tensor products are evaluated on demand.
#[derive(Debug, Clone)]
struct Axis {
    offsets: Vec<usize>,
    entries: Vec<(usize, f64)>,
    /// Covered fraction of each target interval, exactly 1 when it lies
    /// inside the source span.
    target_coverage: Vec<f64>,
    source_coverage: f64,
}

impl Axis {
    fn new(ns: usize, ds: f64, nt: usize, dt: f64, offset: f64) -> Self {
        let mut offsets = Vec::with_capacity(nt + 1);
        let mut entries = Vec::new();
        let mut target_coverage = Vec::with_capacity(nt);
        let span = ns as f64 * ds;
        let mut s = 0;
        let mut left = offset;
        offsets.push(0);
        // Sweep monotone faces in source-local coordinates. Shared faces use
        // identical arithmetic on consecutive rows, including non-nested grids.
        for t in 0..nt {
            let right = ((t + 1) as f64).mul_add(dt, offset);
            while s < ns {
                let lo = s as f64 * ds;
                if lo >= right {
                    break;
                }
                let hi = (s + 1) as f64 * ds;
                let width = hi.min(right) - lo.max(left);
                if width > 0.0 {
                    // Exact unit weight for a fully contained target interval.
                    let weight = if lo <= left && right <= hi {
                        1.0
                    } else {
                        width / dt
                    };
                    entries.push((s, weight));
                }
                if hi > right {
                    break;
                }
                s += 1;
            }
            offsets.push(entries.len());
            target_coverage.push(if left >= 0.0 && right <= span {
                1.0
            } else {
                ((right.min(span) - left.max(0.0)) / dt).clamp(0.0, 1.0)
            });
            left = right;
        }
        let source_coverage = (left.min(span) - offset.max(0.0)).max(0.0) / span;
        Self {
            offsets,
            entries,
            target_coverage,
            source_coverage,
        }
    }

    fn row(&self, t: usize) -> &[(usize, f64)] {
        if t >= self.offsets.len() - 1 {
            return &[];
        }
        &self.entries[self.offsets[t]..self.offsets[t + 1]]
    }
}

fn validate_grid(grid: &Grid) -> KwaversResult<()> {
    grid.prepare_local_cell_lookup()
        .map_err(|e| KwaversError::InvalidInput(format!("Invalid remapping grid: {e:?}")))?;
    Ok(())
}

fn check_shape(shape: [usize; 3], grid: &Grid) -> KwaversResult<()> {
    if shape != [grid.nx, grid.ny, grid.nz] {
        return Err(KwaversError::DimensionMismatch(format!(
            "Field shape {shape:?} differs from grid {:?}",
            grid.dimensions()
        )));
    }
    Ok(())
}

/// Reusable conservative remap for scalar cell averages.
///
/// Cell i spans [origin + i·h, origin + (i+1)·h). Each target average is
/// the sum of source averages weighted by overlap volume / target volume.
/// The source is zero outside its domain. Thus the integral over the common
/// box is preserved, including the full source integral when covered.
/// Storage scales with the sum of axis lengths, even for a dense 3D field.
#[derive(Debug, Clone)]
pub struct UtilConservativeInterpolator {
    source_grid: Grid,
    target_grid: Grid,
    axes: [Axis; 3],
    conservation_mode: ConservationMode,
}

impl UtilConservativeInterpolator {
    /// Build the three sparse interval maps.
    ///
    /// # Errors
    /// Returns an error for invalid grid geometry.
    pub fn new(source: &Grid, target: &Grid, mode: ConservationMode) -> KwaversResult<Self> {
        validate_grid(source)?;
        validate_grid(target)?;
        let ns = [source.nx, source.ny, source.nz];
        let nt = [target.nx, target.ny, target.nz];
        let ds = source.spacing_typed();
        let dt = target.spacing_typed();
        let axes = std::array::from_fn(|d| {
            Axis::new(
                ns[d],
                *ds[d].as_base(),
                nt[d],
                *dt[d].as_base(),
                target.origin[d] - source.origin[d],
            )
        });
        Ok(Self {
            source_grid: source.clone(),
            target_grid: target.clone(),
            axes,
            conservation_mode: mode,
        })
    }

    /// Fraction of source volume inside the target box, independent of field values.
    #[must_use]
    pub fn source_coverage(&self) -> f64 {
        self.axes.iter().map(|a| a.source_coverage).product()
    }

    /// Fraction of target cell `(i, j, k)` covered by the source box: 1 for
    /// an interior cell, 0 for a disjoint or out-of-range cell. The remap of a
    /// uniform source `u` is `target_coverage · u`, so a relaxed update
    /// `old + ω·(remap − target_coverage·old)` leaves uncovered target cells
    /// unchanged (#1797). Separable: the product of three per-axis fractions.
    #[must_use]
    pub fn target_coverage(&self, i: usize, j: usize, k: usize) -> f64 {
        [i, j, k]
            .iter()
            .zip(&self.axes)
            .map(|(&t, axis)| axis.target_coverage.get(t).copied().unwrap_or(0.0))
            .product()
    }

    /// Nonzero (source i, j, k, fraction of target cell) entries for a target
    /// cell. Out-of-range or disjoint cells have no entries.
    pub fn weights(
        &self,
        i: usize,
        j: usize,
        k: usize,
    ) -> impl Iterator<Item = (usize, usize, usize, f64)> + '_ {
        let [x, y, z] = &self.axes;
        let yr = y.row(j);
        let zr = z.row(k);
        x.row(i).iter().flat_map(move |&(sx, wx)| {
            yr.iter().flat_map(move |&(sy, wy)| {
                zr.iter().map(move |&(sz, wz)| (sx, sy, sz, wx * wy * wz))
            })
        })
    }

    /// Apply the operator to an owned field.
    ///
    /// # Errors
    /// Returns an error for a shape mismatch.
    pub fn transfer(&self, source: &Array3<f64>, target: &mut Array3<f64>) -> KwaversResult<()> {
        self.transfer_view(&source.view(), target)
    }

    /// Remap a borrowed field into an existing target buffer.
    ///
    /// # Errors
    /// Returns an error for a shape mismatch before writing any output.
    pub fn transfer_view(
        &self,
        source: &ArrayView3<'_, f64>,
        target: &mut Array3<f64>,
    ) -> KwaversResult<()> {
        check_shape(source.shape(), &self.source_grid)?;
        check_shape(target.shape(), &self.target_grid)?;
        if self.is_identity() {
            target.assign(source);
            return Ok(());
        }
        for i in 0..self.target_grid.nx {
            for j in 0..self.target_grid.ny {
                for k in 0..self.target_grid.nz {
                    target[[i, j, k]] = self
                        .weights(i, j, k)
                        .map(|(x, y, z, w)| source[[x, y, z]] * w)
                        .sum();
                }
            }
        }
        Ok(())
    }

    fn is_identity(&self) -> bool {
        self.source_grid.dimensions() == self.target_grid.dimensions()
            && self.source_grid.spacing() == self.target_grid.spacing()
            && self.source_grid.origin == self.target_grid.origin
    }

    /// Allocate a remapped field, copying directly for identical geometries.
    ///
    /// # Errors
    /// Returns an error if the input shape differs from the source grid.
    pub fn remap(&self, source: &ArrayView3<'_, f64>) -> KwaversResult<Array3<f64>> {
        check_shape(source.shape(), &self.source_grid)?;
        if self.is_identity() {
            return Ok(source.to_contiguous());
        }
        let mut target = Array3::zeros(self.target_grid.dimensions());
        self.transfer_view(source, &mut target)?;
        Ok(target)
    }

    /// Relative change of the full integrals, including any clipping.
    /// Two zero integrals give zero. Invalid inputs or a nonzero target with
    /// a zero reference give infinity so tolerance checks fail closed.
    #[must_use]
    pub fn verify_conservation(&self, source: &Array3<f64>, target: &Array3<f64>) -> f64 {
        Self::integral_change(
            &source.view(),
            &self.source_grid,
            &target.view(),
            &self.target_grid,
            true,
        )
        .unwrap_or(f64::INFINITY)
    }

    /// Relative change of the full field integrals for a nonzero reference.
    ///
    /// # Errors
    /// Rejects incompatible shapes, invalid geometry, zero reference and
    /// non-finite integrals or ratios.
    pub fn relative_integral_error(
        source: &ArrayView3<'_, f64>,
        source_grid: &Grid,
        target: &ArrayView3<'_, f64>,
        target_grid: &Grid,
    ) -> KwaversResult<f64> {
        Self::integral_change(source, source_grid, target, target_grid, false)
    }

    fn integral_change(
        source: &ArrayView3<'_, f64>,
        source_grid: &Grid,
        target: &ArrayView3<'_, f64>,
        target_grid: &Grid,
        allow_both_zero: bool,
    ) -> KwaversResult<f64> {
        fn integral(field: &ArrayView3<'_, f64>, grid: &Grid) -> KwaversResult<f64> {
            validate_grid(grid)?;
            check_shape(field.shape(), grid)?;
            let volume = grid.cell_volume();
            let sum = field.iter().sum::<f64>();
            let value = sum * volume;
            if !value.is_finite() || volume == 0.0 || (value == 0.0 && sum != 0.0) {
                return Err(KwaversError::InvalidInput(
                    "Unrepresentable field integral".into(),
                ));
            }
            Ok(value)
        }
        let a = integral(source, source_grid)?;
        let b = integral(target, target_grid)?;
        if allow_both_zero && a == 0.0 && b == 0.0 {
            return Ok(0.0);
        }
        let error = if a.is_sign_negative() == b.is_sign_negative() {
            (a - b).abs() / a.abs()
        } else {
            1.0 + (b / a).abs()
        };
        if !error.is_finite() {
            return Err(KwaversError::InvalidInput(
                "Zero reference or nonfinite relative error".into(),
            ));
        }
        Ok(error)
    }

    /// Active quantity label.
    #[must_use]
    pub fn conservation_mode(&self) -> ConservationMode {
        self.conservation_mode
    }
    /// Source geometry at construction.
    #[must_use]
    pub fn source_grid(&self) -> &Grid {
        &self.source_grid
    }
    /// Target geometry at construction.
    #[must_use]
    pub fn target_grid(&self) -> &Grid {
        &self.target_grid
    }
    /// Number of nonzero entries in the equivalent three-dimensional operator.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.axes.iter().map(|a| a.entries.len()).product()
    }
}
