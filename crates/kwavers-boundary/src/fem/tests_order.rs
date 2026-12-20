//! Dirichlet rows must not depend on the order conditions were added in
//! (kwavers #1935 review): additive Robin/radiation/Neumann terms go in
//! first and the Dirichlet identity rows last.

use super::manager::FemBoundaryManager;
use super::types::{BoundaryMassScheme, FemBoundaryFace};
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// Dense `n × n` row-major copy, summing duplicate CSR entries.
fn dense(matrix: &CompressedSparseRowMatrix<Complex64>) -> Vec<Complex64> {
    let mut out = vec![c(0.0, 0.0); matrix.rows * matrix.cols];
    for row in 0..matrix.rows {
        let (values, cols) = matrix.get_row(row);
        for (&v, &col) in values.iter().zip(cols) {
            out[row * matrix.cols + col] += v;
        }
    }
    out
}

/// Full 4 × 4 assembled operator `A_ij = 1 + i + 2j` so every row has a
/// stored diagonal and off-diagonals.
fn assembled() -> CompressedSparseRowMatrix<Complex64> {
    let mut matrix = CompressedSparseRowMatrix::create(4, 4);
    for i in 0..4 {
        for j in 0..4 {
            matrix.add_value(i, j, c(1.0 + i as f64 + 2.0 * j as f64, 0.0));
        }
    }
    matrix
}

type Applied = (Vec<Complex64>, Vec<Complex64>, Vec<Complex64>);

fn apply(dirichlet_first: bool) -> Applied {
    let face = FemBoundaryFace {
        nodes: [0, 1, 2],
        area: 3.0,
    };
    let dirichlet = vec![(0, c(5.0, -1.0))];
    let mut manager = FemBoundaryManager::new();
    if dirichlet_first {
        manager.add_dirichlet(dirichlet.clone());
    }
    manager.add_robin_surface(
        vec![face],
        c(2.0, 0.5),
        c(1.0, 1.0),
        BoundaryMassScheme::Consistent,
    );
    manager.add_radiation_surface(vec![face], BoundaryMassScheme::Lumped);
    manager.add_neumann(vec![(0, c(7.0, 0.0)), (3, c(1.0, 0.0))]);
    manager.add_robin(vec![(0, 4.0, c(2.0, 0.0))]);
    if !dirichlet_first {
        manager.add_dirichlet(dirichlet);
    }
    let mut stiffness = assembled();
    let mut mass = assembled();
    let mut rhs = Array1::from_elem([4], c(0.5, 0.0));
    manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 3.0)
        .unwrap();
    (
        dense(&stiffness),
        dense(&mass),
        rhs.iter().copied().collect(),
    )
}

/// A Robin surface added after a Dirichlet set, with a face through the
/// Dirichlet node, must leave that node's identity row `u_0 = g_0`.
#[test]
fn dirichlet_row_survives_later_additive_conditions() {
    let (stiffness, mass, rhs) = apply(true);
    for j in 0..4 {
        let expected = if j == 0 { c(1.0, 0.0) } else { c(0.0, 0.0) };
        assert_eq!(stiffness[j], expected, "stiffness (0,{j})");
        assert_eq!(mass[j], c(0.0, 0.0), "mass (0,{j})");
    }
    assert_eq!(rhs[0], c(5.0, -1.0));
}

#[test]
fn boundary_application_is_order_independent() {
    assert_eq!(apply(true), apply(false));
}
