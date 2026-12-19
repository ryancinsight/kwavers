//! Finite-element assembly onto a precomputed CSR pattern.
//!
//! The global operator `Σ_e P_eᵀ A_e P_e` couples every pair of nodes that
//! share an element, so its pattern is known from the connectivity alone.
//! The symbolic phase builds that pattern once (sorted, coalesced, explicit
//! zeros kept); the numeric phase adds each element block in place with a
//! binary search per entry. Matrices built on one pattern (stiffness and
//! mass) then combine in place (`combine_in_place`). This replaces
//! per-entry insertion, which shifts the whole tail of the storage and is
//! `O(nnz²)` overall (Saad 2003, *Iterative Methods for Sparse Linear
//! Systems*, 2nd ed., §3.4 on CSR assembly).

use super::csr::CompressedSparseRowMatrix;

impl<T: leto_ops::Scalar + Clone> CompressedSparseRowMatrix<T> {
    /// The canonical `size × size` pattern coupling every pair of nodes of
    /// each element, with zero values. Cost `O(B²E log r)` for `E` elements
    /// of `B` nodes and row length `r`; the only transient storage is the
    /// `B²E` column list, compacted in place into the pattern.
    ///
    /// # Errors
    /// Returns an error for a node index `≥ size`.
    pub fn from_element_pattern<const B: usize>(
        size: usize,
        connectivity: &[[usize; B]],
    ) -> Result<Self, String> {
        let mut bucket_start = vec![0_usize; size + 1];
        for nodes in connectivity {
            for &node in nodes {
                if node >= size {
                    return Err(format!(
                        "element node {node} is outside the system dimension {size}"
                    ));
                }
                bucket_start[node + 1] += B;
            }
        }
        for row in 0..size {
            bucket_start[row + 1] += bucket_start[row];
        }
        let mut cursor = bucket_start.clone();
        let mut col_indices = vec![0_usize; bucket_start[size]];
        for nodes in connectivity {
            for &row in nodes {
                col_indices[cursor[row]..cursor[row] + B].copy_from_slice(nodes);
                cursor[row] += B;
            }
        }
        drop(cursor);

        // Sort and deduplicate each row, compacting forward in place: the
        // write position never passes the read position.
        let mut row_pointers = Vec::with_capacity(size + 1);
        row_pointers.push(0);
        let mut write = 0;
        for row in 0..size {
            let bucket = &mut col_indices[bucket_start[row]..bucket_start[row + 1]];
            bucket.sort_unstable();
            let mut previous = None;
            for read in bucket_start[row]..bucket_start[row + 1] {
                let col = col_indices[read];
                if previous != Some(col) {
                    col_indices[write] = col;
                    write += 1;
                    previous = Some(col);
                }
            }
            row_pointers.push(write);
        }
        col_indices.truncate(write);
        col_indices.shrink_to_fit();
        Ok(Self {
            rows: size,
            cols: size,
            values: vec![<T as eunomia::NumericElement>::ZERO; write],
            col_indices,
            row_pointers,
            nnz: write,
        })
    }

    /// `A[nodes[i], nodes[j]] += block(i, j)` for one element on a pattern
    /// from [`Self::from_element_pattern`] (sorted rows), with a binary
    /// search per entry and no insertion.
    ///
    /// # Errors
    /// Returns an error, possibly after adding earlier entries of the block,
    /// when a coupling is not in the pattern or a node is out of range.
    pub fn add_element_block<const B: usize>(
        &mut self,
        nodes: &[usize; B],
        block: impl Fn(usize, usize) -> T,
    ) -> Result<(), String> {
        for (i, &row) in nodes.iter().enumerate() {
            let (Some(&start), Some(&end)) =
                (self.row_pointers.get(row), self.row_pointers.get(row + 1))
            else {
                return Err(format!("element node {row} is outside the CSR rows"));
            };
            let columns = &self.col_indices[start..end];
            for (j, &col) in nodes.iter().enumerate() {
                let Ok(offset) = columns.binary_search(&col) else {
                    return Err(format!(
                        "element coupling ({row}, {col}) is not in the pattern"
                    ));
                };
                self.values[start + offset] += block(i, j);
            }
        }
        Ok(())
    }
}
