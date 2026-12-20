//! Pattern-aware CSR algebra: storage validation, canonical (sorted,
//! coalesced) form and the linear combination `αA + βB`.
//!
//! leto-ops 0.53.2 provides COO→CSR compression (which sums duplicates but
//! drops exact zeros, so it can remove a structurally required diagonal and
//! give two matrices assembled on the same coordinates different patterns;
//! see `csr_element` for the finite-element assembly)
//! and no CSR–CSR sum or in-place entry insertion, so these operations live
//! here on the BEM/FEM CSR type that the boundary managers mutate.

use super::csr::CompressedSparseRowMatrix;

impl<T: leto_ops::Scalar + Clone> CompressedSparseRowMatrix<T> {
    /// Check the CSR invariants: `rows + 1` monotone row pointers from `0` to
    /// `nnz`, equal value/column lengths and every column below `cols`.
    ///
    /// # Errors
    /// Returns a description of the first violated invariant.
    pub fn validate_storage(&self) -> Result<(), String> {
        self.validate_layout()?;
        if let Some(&column) = self.col_indices.iter().find(|&&c| c >= self.cols) {
            return Err(format!(
                "CSR column index {column} is outside column count {}",
                self.cols
            ));
        }
        Ok(())
    }

    /// The `O(rows)` part of [`Self::validate_storage`]: lengths and row
    /// pointers, not column ranges.
    fn validate_layout(&self) -> Result<(), String> {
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
        Ok(())
    }

    /// The same matrix with every row sorted by column and duplicate
    /// entries summed. Explicit zeros stay stored, so the sparsity pattern
    /// (and a stored diagonal) survives.
    ///
    /// # Errors
    /// Returns an error when the storage is malformed
    /// ([`Self::validate_storage`]).
    pub fn canonicalized(&self) -> Result<Self, String> {
        Self::merge_scaled(&[(self, <T as eunomia::NumericElement>::ONE)])
    }

    /// `αA + βB` on the union of the two sparsity patterns, merged by
    /// column within each row (not by storage position), in canonical form
    /// (sorted columns, duplicates summed, explicit zeros kept).
    ///
    /// The FEM Helmholtz operator `K − k²M` is this combination; zipping the
    /// two value arrays by position is only valid when both matrices share
    /// one pattern in one storage order (kwavers #1923).
    ///
    /// When both matrices store exactly the same pattern (equal row pointers
    /// and column indices) the values are zipped in `O(nnz)` and the result
    /// keeps that pattern (canonical if it was). Otherwise the cost is
    /// `O(nnz_A + nnz_B)` plus a per-row sort of `O(r log r)` for row length
    /// `r` (rows that are already sorted sort in linear time).
    ///
    /// # Errors
    /// Returns an error when the shapes differ or either storage is
    /// malformed ([`Self::validate_storage`]).
    pub fn linear_combination(&self, alpha: T, other: &Self, beta: T) -> Result<Self, String> {
        if self.shares_pattern_with(other)? {
            let values = self
                .values
                .iter()
                .zip(&other.values)
                .map(|(&a, &b)| alpha * a + beta * b)
                .collect();
            return Ok(Self {
                values,
                ..self.clone_pattern()
            });
        }
        Self::merge_scaled(&[(self, alpha), (other, beta)])
    }

    /// `self ← α·self + β·other`, with the semantics of
    /// [`Self::linear_combination`]. When both store the same pattern this
    /// is an in-place `O(nnz)` update with no allocation; otherwise `self`
    /// is replaced by the canonical union-pattern merge.
    ///
    /// # Errors
    /// Returns an error, leaving `self` unchanged, when the shapes differ or
    /// either storage is malformed ([`Self::validate_storage`]).
    pub fn combine_in_place(&mut self, alpha: T, other: &Self, beta: T) -> Result<(), String> {
        if self.shares_pattern_with(other)? {
            for (value, &other_value) in self.values.iter_mut().zip(&other.values) {
                *value = alpha * *value + beta * other_value;
            }
            return Ok(());
        }
        let merged = Self::merge_scaled(&[(self, alpha), (other, beta)])?;
        *self = merged;
        Ok(())
    }

    /// Equal shapes are required; `true` when both store exactly the same
    /// row pointers and column indices, with lengths and row pointers valid.
    fn shares_pattern_with(&self, other: &Self) -> Result<bool, String> {
        if (self.rows, self.cols) != (other.rows, other.cols) {
            return Err(format!(
                "CSR linear combination needs equal shapes, got {}x{} and {}x{}",
                self.rows, self.cols, other.rows, other.cols
            ));
        }
        if self.row_pointers != other.row_pointers || self.col_indices != other.col_indices {
            return Ok(false);
        }
        // One shared pattern. The value update never indexes by column, so
        // only the `O(rows)` layout is checked here; a column out of range
        // stays the caller's (unchanged) pattern and is reported by
        // `validate_storage` on any path that reads it.
        self.validate_layout()?;
        other.validate_layout()?;
        Ok(true)
    }

    /// The pattern with an empty value array, for a result that shares it.
    fn clone_pattern(&self) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            values: Vec::new(),
            col_indices: self.col_indices.clone(),
            row_pointers: self.row_pointers.clone(),
            nnz: self.nnz,
        }
    }

    /// `Σ scale_m · A_m` over matrices of one shape, row by row.
    fn merge_scaled(parts: &[(&Self, T)]) -> Result<Self, String> {
        let Some(&(first, _)) = parts.first() else {
            return Err("CSR merge needs at least one matrix".to_owned());
        };
        let (rows, cols) = (first.rows, first.cols);
        let mut capacity = 0_usize;
        for (matrix, _) in parts {
            matrix.validate_storage()?;
            capacity = capacity.saturating_add(matrix.nnz);
        }

        let mut values = Vec::with_capacity(capacity);
        let mut col_indices = Vec::with_capacity(capacity);
        let mut row_pointers = Vec::with_capacity(rows + 1);
        row_pointers.push(0);
        let mut row_buf: Vec<(usize, T)> = Vec::new();
        for row in 0..rows {
            row_buf.clear();
            for &(matrix, scale) in parts {
                let range = matrix.row_pointers[row]..matrix.row_pointers[row + 1];
                row_buf.extend(
                    matrix.col_indices[range.clone()]
                        .iter()
                        .copied()
                        .zip(matrix.values[range].iter().map(|&v| scale * v)),
                );
            }
            // Stable: duplicates are summed in storage order, deterministically.
            row_buf.sort_by_key(|&(col, _)| col);
            for &(col, value) in &row_buf {
                if col_indices.len() > row_pointers[row] && col_indices.last() == Some(&col) {
                    if let Some(last) = values.last_mut() {
                        *last += value;
                    }
                } else {
                    col_indices.push(col);
                    values.push(value);
                }
            }
            row_pointers.push(col_indices.len());
        }
        values.shrink_to_fit();
        col_indices.shrink_to_fit();
        let nnz = values.len();
        Ok(Self {
            rows,
            cols,
            values,
            col_indices,
            row_pointers,
            nnz,
        })
    }
}
