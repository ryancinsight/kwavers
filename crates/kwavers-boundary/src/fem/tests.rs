use super::manager::FemBoundaryManager;
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

#[test]
fn test_fem_boundary_manager_creation() {
    let manager = FemBoundaryManager::new();
    assert!(manager.is_empty());
    assert_eq!(manager.len(), 0);
}

#[test]
fn test_dirichlet_boundary_condition() {
    let mut manager = FemBoundaryManager::new();

    // Add Dirichlet BC: u[0] = 1.0 + 0.5i
    manager.add_dirichlet(vec![(0, Complex64::new(1.0, 0.5))]);

    let mut stiffness = CompressedSparseRowMatrix::create(3, 3);
    let mut mass = CompressedSparseRowMatrix::create(3, 3);
    stiffness.add_value(0, 0, Complex64::new(4.0, 0.0));
    stiffness.add_value(0, 1, Complex64::new(-1.0, 0.0));
    mass.add_value(0, 0, Complex64::new(2.0, 0.0));
    mass.add_value(0, 1, Complex64::new(0.25, 0.0));
    let mut rhs = Array1::zeros([3]);

    manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 1.0)
        .unwrap();

    assert_eq!(rhs[0], Complex64::new(1.0, 0.5));
    assert_eq!(stiffness.get_diagonal(0), Some(Complex64::new(1.0, 0.0)));
    // After Dirichlet: row 0 has identity (diag=1) and zeroed off-diagonal at col 1
    let (stiffness_values, stiffness_cols) = stiffness.get_row(0);
    assert!(!stiffness_values.is_empty());
    assert!(stiffness_cols.contains(&0));
    // Find the diagonal entry
    let diag_idx = stiffness_cols.iter().position(|&c| c == 0).unwrap();
    assert_eq!(stiffness_values[diag_idx], Complex64::new(1.0, 0.0));
    // Off-diagonal entries should be zero
    for i in 0..stiffness_values.len() {
        if stiffness_cols[i] != 0 {
            assert_eq!(stiffness_values[i], Complex64::new(0.0, 0.0));
        }
    }
    // Mass matrix is zeroed for Dirichlet nodes (values set to zero, entries remain)
    let (mass_values, mass_cols) = mass.get_row(0);
    assert!(mass_values.iter().all(|v| *v == Complex64::new(0.0, 0.0)));
    assert!(mass_cols.contains(&0));
}

#[test]
fn test_neumann_boundary_condition() {
    let mut manager = FemBoundaryManager::new();

    // Add Neumann BC: ∂u/∂n[1] = 2.0
    manager.add_neumann(vec![(1, Complex64::new(2.0, 0.0))]);

    let mut stiffness = CompressedSparseRowMatrix::create(3, 3);
    let mut mass = CompressedSparseRowMatrix::create(3, 3);
    let mut rhs = Array1::from_vec(
        3,
        vec![
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
    )
    .unwrap();

    manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 1.0)
        .unwrap();

    assert_eq!(rhs[1], Complex64::new(3.0, 0.0));
}

#[test]
fn test_robin_boundary_condition() {
    let mut manager = FemBoundaryManager::new();

    // Add Robin BC: ∂u/∂n + 0.5*u[2] = 3.0
    manager.add_robin(vec![(2, 0.5, Complex64::new(3.0, 0.0))]);

    let mut stiffness = CompressedSparseRowMatrix::create(3, 3);
    let mut mass = CompressedSparseRowMatrix::create(3, 3);
    let mut rhs = Array1::from_vec(
        3,
        vec![
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
    )
    .unwrap();

    stiffness.set_diagonal(2, Complex64::new(2.0, 0.0));

    manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 1.0)
        .unwrap();

    // Robin adds αu_i to the assembled row: 2.0 + 0.5 (it replaced it with
    // 0.5 before kwavers #1923).
    assert_eq!(stiffness.get_diagonal(2), Some(Complex64::new(2.5, 0.0)));
    assert_eq!(rhs[2], Complex64::new(3.0, 0.0));
}

#[test]
fn test_radiation_boundary_condition() {
    let mut manager = FemBoundaryManager::new();

    // Tributary boundary weight w_0 = 0.25.
    manager.add_radiation(vec![(0, 0.25)]);

    let mut stiffness = CompressedSparseRowMatrix::create(3, 3);
    let mut mass = CompressedSparseRowMatrix::create(3, 3);
    let mut rhs = Array1::zeros([3]);

    stiffness.set_diagonal(0, Complex64::new(1.0, 0.0));

    manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 2.0)
        .unwrap();

    // A_00 = 1 − ik w_0 = 1 − 0.5i: the radiation term is added to the
    // assembled diagonal, not substituted for it (kwavers #1923).
    assert_eq!(stiffness.get_diagonal(0), Some(Complex64::new(1.0, -0.5)));
}

/// A boundary node with no stored diagonal gets one, and a node whose
/// diagonal is stored twice (uncoalesced assembly) keeps both copies' sum.
#[test]
fn test_robin_accumulates_onto_missing_and_duplicate_diagonals() {
    let mut manager = FemBoundaryManager::new();
    manager.add_robin(vec![
        (0, 1.5, Complex64::new(0.0, 0.0)),
        (1, 0.25, Complex64::new(0.0, 0.0)),
    ]);
    let mut stiffness = CompressedSparseRowMatrix::new(
        2,
        2,
        vec![Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)],
        vec![0, 0],
        vec![0, 2, 2],
        2,
    );
    let mut mass = CompressedSparseRowMatrix::create(2, 2);
    let mut rhs = Array1::zeros([2]);

    manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 1.0)
        .unwrap();

    assert_eq!(stiffness.get_diagonal(0), Some(Complex64::new(8.5, 0.0)));
    assert_eq!(stiffness.get_diagonal(1), Some(Complex64::new(0.25, 0.0)));
}

#[test]
fn test_rejects_out_of_bounds_boundary_node_before_csr_access() {
    let mut manager = FemBoundaryManager::new();
    manager.add_neumann(vec![(3, Complex64::new(1.0, 0.0))]);

    let mut stiffness = CompressedSparseRowMatrix::create(3, 3);
    let mut mass = CompressedSparseRowMatrix::create(3, 3);
    let mut rhs = Array1::zeros([3]);

    let error = manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 1.0)
        .unwrap_err();

    assert!(error.to_string().contains("node index 3"));
    assert_eq!(rhs, Array1::zeros([3]));
}

#[test]
fn test_rejects_inconsistent_system_dimensions() {
    let mut manager = FemBoundaryManager::new();
    manager.add_dirichlet(vec![(0, Complex64::new(1.0, 0.0))]);

    let mut stiffness = CompressedSparseRowMatrix::create(3, 3);
    let mut mass = CompressedSparseRowMatrix::create(2, 2);
    let mut rhs = Array1::zeros([3]);

    let error = manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 1.0)
        .unwrap_err();

    assert!(error.to_string().contains("Mass matrix shape"));
}

#[test]
fn test_rejects_nonfinite_robin_and_radiation_parameters() {
    let mut manager = FemBoundaryManager::new();
    manager.add_robin(vec![(0, f64::NAN, Complex64::new(1.0, 0.0))]);

    let mut stiffness = CompressedSparseRowMatrix::create(2, 2);
    let mut mass = CompressedSparseRowMatrix::create(2, 2);
    let mut rhs = Array1::zeros([2]);

    let robin_error = manager
        .apply_all(&mut stiffness, &mut mass, &mut rhs, 1.0)
        .unwrap_err();
    assert!(robin_error.to_string().contains("alpha"));

    let mut radiation = FemBoundaryManager::new();
    radiation.add_radiation(vec![(0, 1.0)]);
    let radiation_error = radiation
        .apply_all(&mut stiffness, &mut mass, &mut rhs, f64::INFINITY)
        .unwrap_err();
    assert!(radiation_error.to_string().contains("wavenumber"));
}
