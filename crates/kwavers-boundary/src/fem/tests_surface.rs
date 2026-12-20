//! Surface-integral Robin and radiation assembly (kwavers #1923).

use super::boundary_mass::{add_boundary_load, add_boundary_mass};
use super::manager::FemBoundaryManager;
use super::types::{BoundaryMassScheme, FemBoundaryFace};
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn dense(matrix: &CompressedSparseRowMatrix<Complex64>) -> Vec<Vec<Complex64>> {
    let mut out = vec![vec![c(0.0, 0.0); matrix.cols]; matrix.rows];
    for (row, out_row) in out.iter_mut().enumerate() {
        let (values, cols) = matrix.get_row(row);
        for (&v, &col) in values.iter().zip(cols) {
            out_row[col] += v;
        }
    }
    out
}

/// Right triangle with legs 2 and 3: area 3.
fn face() -> FemBoundaryFace {
    FemBoundaryFace::from_vertices(
        [0, 1, 2],
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
    )
}

#[test]
fn face_area_from_vertices() {
    assert!((face().area - 3.0).abs() < 1e-15);
}

/// Consistent P1 face mass `|T|(1 + δ_ij)/12` scaled by α, added onto an
/// assembled diagonal; its total `Σ_ij M_ij = |T|` equals the lumped total.
#[test]
fn consistent_boundary_mass_matches_p1_formula_and_adds() {
    let alpha = c(2.0, -1.0);
    let mut matrix = CompressedSparseRowMatrix::create(4, 4);
    matrix.add_value(1, 1, c(10.0, 0.0));
    add_boundary_mass(
        &mut matrix,
        &[face()],
        alpha,
        BoundaryMassScheme::Consistent,
    )
    .unwrap();
    let m = dense(&matrix);
    for i in 0..3 {
        for j in 0..3 {
            let base = if (i, j) == (1, 1) { 10.0 } else { 0.0 };
            let expected = c(base, 0.0) + alpha * (3.0 * if i == j { 2.0 } else { 1.0 } / 12.0);
            assert!((m[i][j] - expected).norm() < 1e-14, "({i},{j})");
        }
    }
    assert_eq!(m[3], vec![c(0.0, 0.0); 4]);

    let mut lumped = CompressedSparseRowMatrix::create(4, 4);
    add_boundary_mass(&mut lumped, &[face()], alpha, BoundaryMassScheme::Lumped).unwrap();
    let total = |m: &[Vec<Complex64>]| m.iter().flatten().fold(c(0.0, 0.0), |a, &b| a + b);
    let consistent_only = {
        let mut only = CompressedSparseRowMatrix::create(4, 4);
        add_boundary_mass(&mut only, &[face()], alpha, BoundaryMassScheme::Consistent).unwrap();
        dense(&only)
    };
    assert!((total(&consistent_only) - alpha * 3.0).norm() < 1e-14);
    assert!((total(&dense(&lumped)) - alpha * 3.0).norm() < 1e-14);
    assert_eq!(lumped.get_diagonal(0), Some(alpha * 1.0));
    assert_eq!(lumped.get_row(0).0.len(), 1, "lumped mass is diagonal");
}

#[test]
fn boundary_load_is_one_third_of_face_area_per_vertex() {
    let mut rhs = Array1::from_elem(4, c(1.0, 0.0));
    add_boundary_load(&mut rhs, &[face()], c(0.0, 6.0)).unwrap();
    for i in 0..3 {
        assert!((rhs[i] - c(1.0, 6.0)).norm() < 1e-14);
    }
    assert_eq!(rhs[3], c(1.0, 0.0));
}

/// The manager's surface radiation is `−ik M_Γ` added to `K − k²M`, and
/// surface Robin also adds its load.
#[test]
fn manager_surface_conditions_add_mass_and_load() {
    let k = 2.0;
    let mut manager = FemBoundaryManager::new();
    manager.add_radiation_surface(vec![face()], BoundaryMassScheme::Consistent);
    manager.add_robin_surface(
        vec![face()],
        c(1.0, 0.0),
        c(3.0, 0.0),
        BoundaryMassScheme::Lumped,
    );
    let mut stiffness = CompressedSparseRowMatrix::create(3, 3);
    stiffness.add_value(0, 0, c(5.0, 0.0));
    let mut mass = CompressedSparseRowMatrix::create(3, 3);
    let mut rhs = Array1::zeros([3]);
    manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, k)
        .unwrap();

    // 5 − 2i·(3·2/12) + 1·(3/3) = 6 − i.
    assert_eq!(stiffness.get_diagonal(0), Some(c(6.0, -1.0)));
    let off = dense(&stiffness)[0][1];
    assert!((off - c(0.0, -k * 3.0 / 12.0)).norm() < 1e-14);
    assert!((rhs[2] - c(3.0, 0.0)).norm() < 1e-14);
}

#[test]
fn surface_assembly_rejects_bad_faces_before_mutation() {
    let mut matrix = CompressedSparseRowMatrix::create(2, 2);
    let error = add_boundary_mass(
        &mut matrix,
        &[face()],
        c(1.0, 0.0),
        BoundaryMassScheme::Lumped,
    )
    .unwrap_err();
    assert!(error.to_string().contains("node index 2"), "{error}");
    assert_eq!(matrix.nnz, 0);

    let negative = FemBoundaryFace {
        nodes: [0, 1, 0],
        area: -1.0,
    };
    let error = add_boundary_mass(
        &mut matrix,
        &[negative],
        c(1.0, 0.0),
        BoundaryMassScheme::Lumped,
    )
    .unwrap_err();
    assert!(error.to_string().contains("area"), "{error}");

    let mut rhs = Array1::zeros([3]);
    assert!(add_boundary_load(&mut rhs, &[face()], c(f64::NAN, 0.0)).is_err());
}
