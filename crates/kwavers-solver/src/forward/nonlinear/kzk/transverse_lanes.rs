//! Transverse Fourier filter over a group of retarded-time samples.
//!
//! The field is stored as `[nx, ny, nt]`, so one transverse plane touches a new
//! page per element. Neighbouring time samples share cache lines and pages, so
//! [`GROUP`] of them are filtered together, one axis at a time over contiguous
//! lanes. Every pass is one parallel loop over disjoint lanes: a two-dimensional
//! transform per plane would nest its own parallel loop inside and transpose
//! each plane four times instead of two.

use std::sync::Arc;

use apollo::{FftPlan1D, PlanCacheProvider, Shape1D};
use kwavers_math::fft::Complex64;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

/// Time samples filtered together. A waveform's share of a group is one 1 KiB run
/// in memory, long enough to outweigh the jump to the next waveform.
pub(super) const GROUP: usize = 64;

/// Lanes transposed together. Eight fill two cache lines.
const BLOCK: usize = 8;

/// Transforms and scratch for one transverse grid.
#[derive(Debug)]
pub(super) struct TransverseLanes {
    along_x: Arc<FftPlan1D<f64>>,
    along_y: Arc<FftPlan1D<f64>>,
    /// The group as `[x][sample][y]`.
    rows: Vec<Complex64>,
    /// The group as `[y][sample][x]`.
    columns: Vec<Complex64>,
}

impl TransverseLanes {
    pub(super) fn new(nx: usize, ny: usize) -> Self {
        let plan = |n| {
            <f64 as PlanCacheProvider>::get_1d_plan(
                Shape1D::new(n).expect("invariant: KZK transverse extents are nonzero"),
            )
        };
        Self {
            along_x: plan(nx),
            along_y: plan(ny),
            rows: Vec::new(),
            columns: Vec::new(),
        }
    }

    pub(super) fn shape(&self) -> [usize; 2] {
        [self.along_x.len(), self.along_y.len()]
    }

    /// Filter the samples `first..nt` of a `[nx, ny, nt]` field in place.
    ///
    /// `filter(t, y, column)` multiplies the transverse spectrum of sample `t`
    /// at the wavenumber index `y`; `column` runs over the wavenumbers along x.
    pub(super) fn filter_field<F>(
        &mut self,
        field: &mut [Complex64],
        nt: usize,
        first: usize,
        filter: F,
    ) where
        F: Fn(usize, usize, &mut [Complex64]) + Send + Sync,
    {
        let [nx, ny] = self.shape();
        assert_eq!(field.len(), nx * ny * nt, "KZK transverse field length");
        for start in (first..nt).step_by(GROUP) {
            let count = GROUP.min(nt - start);
            let source: &[Complex64] = field;
            self.filter_group(
                count,
                |x, rows| {
                    let slab = &source[x * ny * nt..][..ny * nt];
                    for (y, series) in slab.chunks_exact(nt).enumerate() {
                        for (p, &value) in series[start..start + count].iter().enumerate() {
                            rows[p * ny + y] = value;
                        }
                    }
                },
                |p, y, column| filter(start + p, y, column),
            );
            let rows = &self.rows;
            for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(field, ny * nt, |x, slab| {
                let rows = &rows[x * count * ny..][..count * ny];
                for (y, series) in slab.chunks_exact_mut(nt).enumerate() {
                    for (p, value) in series[start..start + count].iter_mut().enumerate() {
                        *value = rows[p * ny + y];
                    }
                }
            });
        }
    }

    /// Filter `count` planes and return them as `[x][plane][y]`.
    ///
    /// `load(x, rows)` writes the values at `x` as `[plane][y]`.
    pub(super) fn filter_group<L, F>(&mut self, count: usize, load: L, filter: F) -> &[Complex64]
    where
        L: Fn(usize, &mut [Complex64]) + Send + Sync,
        F: Fn(usize, usize, &mut [Complex64]) + Send + Sync,
    {
        let [nx, ny] = self.shape();
        let length = nx * count * ny;
        if self.rows.len() < length {
            self.rows.resize(length, Complex64::default());
            self.columns.resize(length, Complex64::default());
        }
        let (along_x, along_y) = (&*self.along_x, &*self.along_y);
        let rows = &mut self.rows[..length];
        let columns = &mut self.columns[..length];

        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(rows, count * ny, |x, rows| {
            load(x, rows);
            for row in rows.chunks_exact_mut(ny) {
                along_y.forward_complex_slice_inplace(row);
            }
        });
        let spectra: &[Complex64] = rows;
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
            columns,
            BLOCK * count * nx,
            |block, columns| {
                let first = block * BLOCK;
                transpose(spectra, ny, first, columns, nx, count);
                for (i, column) in columns.chunks_exact_mut(nx).enumerate() {
                    along_x.forward_complex_slice_inplace(column);
                    filter(i % count, first + i / count, column);
                    along_x.inverse_complex_slice_inplace(column);
                }
            },
        );
        let columns: &[Complex64] = columns;
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
            rows,
            BLOCK * count * ny,
            |block, rows| {
                transpose(columns, nx, block * BLOCK, rows, ny, count);
                for row in rows.chunks_exact_mut(ny) {
                    along_y.inverse_complex_slice_inplace(row);
                }
            },
        );
        &self.rows[..length]
    }
}

/// Fill `target`, `[lane][plane][i]` from the lane `first` on, with the values
/// `source[i][plane][lane]`.
fn transpose(
    source: &[Complex64],
    source_length: usize,
    first: usize,
    target: &mut [Complex64],
    target_length: usize,
    count: usize,
) {
    let width = target.len() / (count * target_length);
    for (row, values) in source.chunks_exact(source_length).enumerate() {
        let (i, p) = (row / count, row % count);
        for (lane, &value) in values[first..first + width].iter().enumerate() {
            target[(lane * count + p) * target_length + i] = value;
        }
    }
}
