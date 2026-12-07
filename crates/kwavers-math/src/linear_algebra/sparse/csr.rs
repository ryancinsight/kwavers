//! Compressed Sparse Row matrix implementation for BEM/FEM solvers.
//!
//! This module provides the domain-specific `CompressedSparseRowMatrix` type
//! used throughout the boundary element and finite element solvers.

pub use eunomia::Complex64;

/// Compressed Sparse Row matrix for BEM/FEM systems.
///
/// This is a domain-specific wrapper around CSR format that adds BEM-specific
/// functionality while maintaining compatibility with leto-ops sparse kernels.
#[derive(Debug, Clone)]
pub struct CompressedSparseRowMatrix<T> {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<T>,
    pub col_indices: Vec<usize>,
    pub row_pointers: Vec<usize>,
    pub nnz: usize,
}

impl<T: leto_ops::Scalar + Clone> CompressedSparseRowMatrix<T> {
    /// Create a new CSR matrix with the given dimensions and data.
    #[inline]
    pub fn new(
        rows: usize,
        cols: usize,
        values: Vec<T>,
        col_indices: Vec<usize>,
        row_pointers: Vec<usize>,
        nnz: usize,
    ) -> Self {
        Self {
            rows,
            cols,
            values,
            col_indices,
            row_pointers,
            nnz,
        }
    }

    /// Create a new CSR matrix with the given dimensions and pre-allocated capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(rows: usize, cols: usize, capacity: usize) -> Self {
        let values = Vec::with_capacity(capacity);
        let col_indices = Vec::with_capacity(capacity);
        let row_pointers = vec![0; rows + 1];
        Self {
            rows,
            cols,
            values,
            col_indices,
            row_pointers,
            nnz: 0,
        }
    }

    /// Create a new empty CSR matrix with the given dimensions.
    #[inline]
    #[must_use]
    pub fn create(rows: usize, cols: usize) -> Self {
        let values = Vec::new();
        let col_indices = Vec::new();
        let row_pointers = vec![0; rows + 1];
        Self {
            rows,
            cols,
            values,
            col_indices,
            row_pointers,
            nnz: 0,
        }
    }

    /// Get the number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Get the number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Get the number of nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Convert to a leto-ops CsrMatrix for use with sparse kernels.
    ///
    /// # Errors
    ///
    /// Returns an error when the stored values, column indices, row pointers, or dimensions do
    /// not satisfy the leto-ops CSR representation contract.
    pub fn to_csr(&self) -> Result<leto_ops::application::sparse::CsrMatrix<T>, String> {
        leto_ops::application::sparse::CsrMatrix::from_parts(
            self.values.clone(),
            self.col_indices.clone(),
            self.row_pointers.clone(),
            self.rows,
            self.cols,
        )
        .map_err(|e| e.to_string())
    }

    /// Zero out all entries in the given row.
    pub fn zero_row(&mut self, row: usize) {
        if row >= self.rows {
            return;
        }
        let start = self.row_pointers[row];
        let end = if row + 1 < self.rows {
            self.row_pointers[row + 1]
        } else {
            self.nnz
        };
        for i in start..end {
            self.values[i] = <T as eunomia::NumericElement>::ZERO;
        }
    }

    /// Set a diagonal entry. If the diagonal is not stored, it is added.
    pub fn set_diagonal(&mut self, row: usize, value: T) {
        if row >= self.rows || row >= self.cols {
            return;
        }
        let start = self.row_pointers[row];
        let end = if row + 1 < self.rows {
            self.row_pointers[row + 1]
        } else {
            self.nnz
        };
        for i in start..end {
            if self.col_indices[i] == row {
                self.values[i] = value;
                return;
            }
        }
        self.insert_at_row_end(row, row, value);
    }

    /// Get a diagonal entry. Returns None if the diagonal is not stored.
    #[must_use]
    pub fn get_diagonal(&self, row: usize) -> Option<T> {
        if row >= self.rows || row >= self.cols {
            return None;
        }
        let start = self.row_pointers[row];
        let end = if row + 1 < self.rows {
            self.row_pointers[row + 1]
        } else {
            self.nnz
        };
        for i in start..end {
            if self.col_indices[i] == row {
                return Some(self.values[i]);
            }
        }
        None
    }

    /// Get all non-zero values and column indices for a given row.
    /// Returns a tuple of (values, col_indices) for the specified row.
    #[must_use]
    pub fn get_row(&self, row: usize) -> (&[T], &[usize]) {
        if row >= self.rows {
            return (&[], &[]);
        }
        let start = self.row_pointers[row];
        let end = if row + 1 < self.rows {
            self.row_pointers[row + 1]
        } else {
            self.nnz
        };
        (&self.values[start..end], &self.col_indices[start..end])
    }

    /// Add a value to an existing entry. If the entry doesn't exist, it is added.
    pub fn add_value(&mut self, row: usize, col: usize, value: T) {
        if row >= self.rows || col >= self.cols {
            return;
        }
        let start = self.row_pointers[row];
        let end = if row + 1 < self.rows {
            self.row_pointers[row + 1]
        } else {
            self.nnz
        };
        for i in start..end {
            if self.col_indices[i] == col {
                self.values[i] += value;
                return;
            }
        }
        self.insert_at_row_end(row, col, value);
    }

    fn insert_at_row_end(&mut self, row: usize, col: usize, value: T) {
        let position = self.row_pointers[row + 1];
        self.values.insert(position, value);
        self.col_indices.insert(position, col);
        for pointer in &mut self.row_pointers[row + 1..] {
            *pointer += 1;
        }
        self.nnz += 1;
    }

    /// Zero out all off-diagonal entries in the given row.
    pub fn zero_row_off_diagonals(&mut self, row: usize) {
        if row >= self.rows {
            return;
        }
        let start = self.row_pointers[row];
        let end = if row + 1 < self.rows {
            self.row_pointers[row + 1]
        } else {
            self.nnz
        };
        for i in start..end {
            if self.col_indices[i] != row {
                self.values[i] = <T as eunomia::NumericElement>::ZERO;
            }
        }
    }

    /// Compress the matrix by removing explicit zeros.
    /// This removes entries that are exactly zero from the sparse representation.
    #[must_use]
    pub fn compress(&self) -> Self {
        let mut new_values = Vec::new();
        let mut new_col_indices = Vec::new();
        let mut new_row_pointers = vec![0; self.rows + 1];

        for row in 0..self.rows {
            let start = self.row_pointers[row];
            let end = if row + 1 < self.rows {
                self.row_pointers[row + 1]
            } else {
                self.nnz
            };

            let mut row_nnz = 0;
            for i in start..end {
                let val = self.values[i];
                if val != <T as eunomia::NumericElement>::ZERO {
                    new_values.push(val);
                    new_col_indices.push(self.col_indices[i]);
                    row_nnz += 1;
                }
            }

            // Update row pointer
            let current_ptr = if row > 0 { new_row_pointers[row] } else { 0 };
            new_row_pointers[row + 1] = current_ptr + row_nnz;
        }

        let nnz = new_values.len();
        Self {
            rows: self.rows,
            cols: self.cols,
            values: new_values,
            col_indices: new_col_indices,
            row_pointers: new_row_pointers,
            nnz,
        }
    }
}

impl CompressedSparseRowMatrix<Complex64> {
    /// Convert the CSR storage to the dense array accepted by Leto's complex
    /// linear-system solver.
    ///
    /// Duplicate entries are accumulated, preserving the mathematical value
    /// of a CSR assembly that has not yet been coalesced.
    ///
    /// # Errors
    /// Returns an error when the CSR storage invariants are invalid or the
    /// dense allocation/array construction cannot be represented.
    pub fn to_dense_array(&self) -> Result<leto::Array2<Complex64>, String> {
        let expected_row_pointer_len = self
            .rows
            .checked_add(1)
            .ok_or_else(|| "CSR row-pointer length overflows usize".to_owned())?;
        if self.row_pointers.len() != expected_row_pointer_len {
            return Err("CSR row-pointer length must equal rows + 1".to_owned());
        }
        if self.values.len() != self.col_indices.len() || self.nnz != self.values.len() {
            return Err("CSR values, columns, and nnz lengths disagree".to_owned());
        }
        if self.row_pointers.first().copied() != Some(0)
            || self.row_pointers.last().copied() != Some(self.nnz)
            || self
                .row_pointers
                .windows(2)
                .any(|window| window[0] > window[1])
        {
            return Err("CSR row pointers are not monotone or do not bound nnz".to_owned());
        }

        let dense_len = self
            .rows
            .checked_mul(self.cols)
            .ok_or_else(|| "CSR dense shape overflows usize".to_owned())?;
        let mut dense = vec![Complex64::new(0.0, 0.0); dense_len];
        for row in 0..self.rows {
            let start = self.row_pointers[row];
            let end = self.row_pointers[row + 1];
            for offset in start..end {
                let column = self.col_indices[offset];
                if column >= self.cols {
                    return Err(format!(
                        "CSR column index {column} is outside column count {}",
                        self.cols
                    ));
                }
                dense[row * self.cols + column] += self.values[offset];
            }
        }

        leto::Array2::from_vec([self.rows, self.cols], dense)
            .map_err(|error| format!("failed to construct dense CSR array: {error}"))
    }
}

/// Type alias for Complex64 CSR matrices used in BEM solvers.
pub type CsrMatrixComplex = CompressedSparseRowMatrix<Complex64>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insertions_into_earlier_rows_preserve_later_rows() {
        let mut matrix = CompressedSparseRowMatrix::create(4, 4);
        matrix.add_value(3, 1, 9.0);
        matrix.add_value(1, 3, 5.0);
        matrix.set_diagonal(0, 2.0);
        matrix.add_value(1, 3, 1.0);
        matrix.set_diagonal(3, 4.0);
        matrix.add_value(2, 0, 7.0);

        assert_eq!(matrix.row_pointers, [0, 1, 2, 3, 5]);
        assert_eq!(matrix.get_row(0), (&[2.0][..], &[0][..]));
        assert_eq!(matrix.get_row(1), (&[6.0][..], &[3][..]));
        assert_eq!(matrix.get_row(2), (&[7.0][..], &[0][..]));
        assert_eq!(matrix.get_row(3), (&[9.0, 4.0][..], &[1, 3][..]));
    }
}
