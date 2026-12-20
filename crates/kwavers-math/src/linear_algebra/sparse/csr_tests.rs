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

/// Same storage pattern (uncoalesced, unsorted): the in-place update and
/// the fast-path combination keep that pattern, reuse the value buffer and
/// equal the dense `αA + βB`; a malformed twin is still rejected.
#[test]
fn shared_pattern_combination_is_in_place() {
    let a = uncoalesced();
    let mut b = uncoalesced();
    b.values = vec![1.0, -2.0, 0.5, 4.0, 8.0];
    let expected: Vec<Vec<f64>> = {
        let (da, db) = (dense(&a), dense(&b));
        (0..3)
            .map(|r| (0..3).map(|c| 2.0 * da[r][c] - 3.0 * db[r][c]).collect())
            .collect()
    };

    let combined = a.linear_combination(2.0, &b, -3.0).unwrap();
    assert_eq!(combined.col_indices, a.col_indices);
    assert_eq!(combined.row_pointers, a.row_pointers);
    assert_eq!(dense(&combined), expected);

    let mut in_place = a.clone();
    let buffer = in_place.values.as_ptr();
    in_place.combine_in_place(2.0, &b, -3.0).unwrap();
    assert_eq!(in_place.values.as_ptr(), buffer, "no reallocation");
    assert_eq!(in_place.values, combined.values);

    let mut short = b.clone();
    short.values.pop();
    assert!(in_place.combine_in_place(1.0, &short, 1.0).is_err());
}

/// Different patterns still merge by column in place of `self`.
#[test]
fn combine_in_place_falls_back_to_union_merge() {
    let k = uncoalesced();
    let m = CompressedSparseRowMatrix::new(3, 3, vec![1.0, 2.0], vec![1, 0], vec![0, 0, 1, 2], 2);
    let mut in_place = k.clone();
    in_place.combine_in_place(1.0, &m, -4.0).unwrap();
    let merged = k.linear_combination(1.0, &m, -4.0).unwrap();
    assert_eq!(in_place.values, merged.values);
    assert_eq!(in_place.col_indices, merged.col_indices);
    assert_eq!(dense(&in_place)[1], [0.0, -4.0, 5.0]);
}

/// Two P1 "elements" sharing nodes 1 and 2 (with node 3 unused): the
/// pattern holds exactly the couplings of nodes sharing an element, rows
/// sorted, values zero; blocks add in place, an exact-zero sum stays stored,
/// and stiffness and mass built on one pattern combine in place.
#[test]
fn element_assembly_builds_one_canonical_pattern() {
    let connectivity = [[2, 0, 1], [1, 2, 4]];
    let mut k = CompressedSparseRowMatrix::<f64>::from_element_pattern(5, &connectivity).unwrap();
    assert_eq!(k.row_pointers, [0, 3, 7, 11, 11, 14]);
    assert_eq!(k.col_indices, [0, 1, 2, 0, 1, 2, 4, 0, 1, 2, 4, 1, 2, 4]);
    assert!(k.values.iter().all(|&v| v == 0.0));
    k.validate_storage().unwrap();

    let mut m = k.clone();
    for nodes in &connectivity {
        k.add_element_block(nodes, |i, j| (1 + i + 3 * j) as f64)
            .unwrap();
        m.add_element_block(nodes, |i, j| if i == j { 2.0 } else { -1.0 })
            .unwrap();
    }
    k.add_element_block(&[1, 2], |_, _| 0.0).unwrap();
    let dk = dense(&k);
    // Node 2 is local 0 in element 0 and local 1 in element 1.
    assert_eq!(dk[2][2], 1.0 + 5.0);
    assert_eq!(dk[2][0], 4.0);
    assert_eq!(dk[1][2], 3.0 + 4.0);
    assert_eq!(dk[3], [0.0; 5]);

    let buffer = k.values.as_ptr();
    k.combine_in_place(1.0, &m, -4.0).unwrap();
    assert_eq!(
        k.values.as_ptr(),
        buffer,
        "shared pattern combines in place"
    );
    assert_eq!(dense(&k)[2][2], 6.0 - 4.0 * 4.0);

    assert!(
        k.add_element_block(&[0, 4], |_, _| 1.0).is_err(),
        "(0, 4) not coupled"
    );
    let error = CompressedSparseRowMatrix::<f64>::from_element_pattern(3, &[[0, 3]]).unwrap_err();
    assert!(error.contains("node 3"), "{error}");
}
