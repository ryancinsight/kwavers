//! Tests for the BEM/FEM CSR type: accumulation, diagonal access on
//! uncoalesced storage and the pattern-aware linear combination (#1923).

use super::csr::CompressedSparseRowMatrix;

fn dense(matrix: &CompressedSparseRowMatrix<f64>) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; matrix.cols]; matrix.rows];
    for (row, out_row) in out.iter_mut().enumerate() {
        let (values, cols) = matrix.get_row(row);
        for (&v, &c) in values.iter().zip(cols) {
            out_row[c] += v;
        }
    }
    out
}

/// Row 0 stores the diagonal twice (3 + 4) and column 2 once; row 1 has no
/// diagonal. Columns are deliberately unsorted.
fn uncoalesced() -> CompressedSparseRowMatrix<f64> {
    CompressedSparseRowMatrix::new(
        3,
        3,
        vec![3.0, 1.0, 4.0, 5.0, 2.0],
        vec![0, 2, 0, 2, 2],
        vec![0, 3, 4, 5],
        5,
    )
}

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

/// The diagonal read sums duplicate copies, a write assigns the summed
/// value, and accumulating onto a missing diagonal inserts it.
#[test]
fn diagonal_access_respects_duplicates_and_missing_entries() {
    let mut matrix = uncoalesced();
    assert_eq!(matrix.get_diagonal(0), Some(7.0));
    assert_eq!(matrix.get_diagonal(1), None);

    matrix.add_value(0, 0, 0.5);
    assert_eq!(matrix.get_diagonal(0), Some(7.5));
    matrix.add_value(1, 1, -2.0);
    assert_eq!(matrix.get_diagonal(1), Some(-2.0));

    matrix.set_diagonal(0, 1.0);
    assert_eq!(matrix.get_diagonal(0), Some(1.0));
    assert_eq!(dense(&matrix)[0], [1.0, 0.0, 1.0]);
}

#[test]
fn canonical_form_sorts_and_sums_but_keeps_explicit_zeros() {
    let mut matrix = uncoalesced();
    matrix.add_value(2, 1, 0.0);
    let canonical = matrix.canonicalized().unwrap();
    assert_eq!(canonical.row_pointers, [0, 2, 3, 5]);
    assert_eq!(canonical.col_indices, [0, 2, 2, 1, 2]);
    assert_eq!(canonical.values, [7.0, 1.0, 5.0, 0.0, 2.0]);
    assert_eq!(dense(&canonical), dense(&matrix));
}

/// `K − k²M` where M has an entry K lacks, a different storage order and a
/// duplicate: merging by column gives the dense difference, whereas the old
/// positional zip paired unrelated entries.
#[test]
fn linear_combination_merges_different_patterns_by_column() {
    let k = uncoalesced();
    let m = CompressedSparseRowMatrix::new(
        3,
        3,
        vec![1.0, 2.0, 0.5, 0.5, 3.0],
        vec![2, 0, 1, 1, 2],
        vec![0, 2, 4, 5],
        5,
    );
    let combined = k.linear_combination(1.0, &m, -4.0).unwrap();
    let (dk, dm) = (dense(&k), dense(&m));
    let expected: Vec<Vec<f64>> = (0..3)
        .map(|r| (0..3).map(|c| dk[r][c] - 4.0 * dm[r][c]).collect())
        .collect();
    assert_eq!(dense(&combined), expected);
    assert_eq!(combined.row_pointers, [0, 2, 4, 5]);
    assert_eq!(combined.col_indices, [0, 2, 1, 2, 2]);

    let positional: Vec<f64> = k
        .values
        .iter()
        .zip(&m.values)
        .map(|(a, b)| a - 4.0 * b)
        .collect();
    assert_ne!(positional, combined.values, "positional zip is wrong here");
}

#[test]
fn linear_combination_rejects_shape_mismatch_and_bad_storage() {
    let a = CompressedSparseRowMatrix::<f64>::create(2, 2);
    let b = CompressedSparseRowMatrix::<f64>::create(3, 2);
    assert!(a.linear_combination(1.0, &b, 1.0).is_err());

    let bad = CompressedSparseRowMatrix::new(2, 2, vec![1.0], vec![5], vec![0, 1, 1], 1);
    let error = bad.canonicalized().unwrap_err();
    assert!(error.contains("column index 5"), "{error}");
}
