//! Flat row-major dense table for small calibration and symbol fits.
//!
//! Several Pinton-era calibration paths assemble small dense working sets:
//! direction tables (one row per sampled direction) and the normal
//! equations of their least-squares fits. Storing those as nested vectors
//! scatters one allocation per row on a hot calibration path; a single
//! flat backing store with explicit row stride keeps the same row-wise
//! access with one allocation. The actual elimination reuses the shared
//! dense solver in kwavers-math, so there is exactly one
//! Gaussian-elimination implementation in the workspace.

use kwavers_core::error::{KwaversError, KwaversResult};

/// Small dense row-major table: `rows` rows of `cols` `f64` values.
#[derive(Debug, Clone, Default)]
pub struct DenseTable {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl DenseTable {
    /// Empty table with the given shape; all values zero.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Append one row.
    ///
    /// # Errors
    /// Returns [`KwaversError::InvalidInput`] if the row width does not
    /// match the table width.
    pub fn push_row(&mut self, row: &[f64]) -> KwaversResult<()> {
        if row.len() != self.cols {
            return Err(KwaversError::InvalidInput(format!(
                "DenseTable row width {} does not match the table width {}",
                row.len(),
                self.cols
            )));
        }
        self.data.extend_from_slice(row);
        self.rows += 1;
        Ok(())
    }

    /// Row `i` as a slice.
    #[must_use]
    pub fn row(&self, i: usize) -> &[f64] {
        let start = i * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Element at `(row, col)`.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    /// Add `value` to the element at `(row, col)`.
    pub fn add(&mut self, row: usize, col: usize, value: f64) {
        self.data[row * self.cols + col] += value;
    }

    /// Iterate over the rows in order.
    #[must_use]
    pub fn iter_rows(&self) -> impl ExactSizeIterator<Item = &[f64]> + '_ {
        (0..self.rows).map(|i| self.row(i))
    }

    /// Whole backing store in row-major order, for routines (like the
    /// shared dense solver) that address the flat layout directly.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_shape_and_push_row_roundtrip() {
        let mut table = DenseTable::zeros(0, 3);
        assert_eq!(table.rows(), 0);
        assert_eq!(table.cols(), 3);
        table.push_row(&[1.0, 2.0, 3.0]).unwrap();
        table.push_row(&[4.0, 5.0, 6.0]).unwrap();
        assert_eq!(table.rows(), 2);
        assert_eq!(table.row(0), &[1.0, 2.0, 3.0]);
        assert_eq!(table.row(1), &[4.0, 5.0, 6.0]);
        assert_eq!(table.iter_rows().len(), 2);
    }

    #[test]
    fn width_mismatch_is_refused() {
        let mut table = DenseTable::zeros(0, 2);
        assert!(table.push_row(&[1.0]).is_err());
        assert!(table.push_row(&[1.0, 2.0, 3.0]).is_err());
        assert_eq!(table.rows(), 0);
    }

    #[test]
    fn add_accumulates_in_place() {
        let mut table = DenseTable::zeros(2, 2);
        table.add(0, 0, 1.5);
        table.add(0, 0, 2.5);
        table.add(1, 1, -1.0);
        assert_eq!(table.get(0, 0), 4.0);
        assert_eq!(table.get(0, 1), 0.0);
        assert_eq!(table.get(1, 1), -1.0);
    }
}
