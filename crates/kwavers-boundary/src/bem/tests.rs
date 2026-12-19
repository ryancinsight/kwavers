use super::manager::BemBoundaryManager;
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

#[test]
fn test_bem_boundary_manager_creation() {
    let manager = BemBoundaryManager::new();
    assert!(manager.is_empty());
    assert_eq!(manager.len(), 0);
}

#[test]
fn test_dirichlet_boundary_condition() {
    let mut manager = BemBoundaryManager::new();
    manager.add_dirichlet(vec![(0, Complex64::new(1.0, 0.5))]);

    let mut h_matrix = CompressedSparseRowMatrix::create(3, 3);
    let mut g_matrix = CompressedSparseRowMatrix::create(3, 3);
    let mut boundary_values = Array1::zeros([3]);

    manager
        .apply_all(&mut h_matrix, &mut g_matrix, &mut boundary_values, 1.0)
        .unwrap();

    assert_eq!(boundary_values[0], Complex64::new(1.0, 0.5));
    assert_eq!(manager.len(), 1);
}

#[test]
fn test_neumann_boundary_condition() {
    let mut manager = BemBoundaryManager::new();
    manager.add_neumann(vec![(1, Complex64::new(2.0, 0.0))]);

    let mut h_matrix = CompressedSparseRowMatrix::create(3, 3);
    let mut g_matrix = CompressedSparseRowMatrix::create(3, 3);
    let mut boundary_values = Array1::zeros([3]);

    manager
        .apply_all(&mut h_matrix, &mut g_matrix, &mut boundary_values, 1.0)
        .unwrap();

    assert_eq!(boundary_values[1], Complex64::new(2.0, 0.0));
    assert_eq!(manager.len(), 1);
}

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// H and G with different sparsity: H is the identity plus H_01, G is full
/// except G_20, so H + G·diag(α) inserts entries H lacks.
fn h_and_g() -> (
    CompressedSparseRowMatrix<Complex64>,
    CompressedSparseRowMatrix<Complex64>,
) {
    let mut h = CompressedSparseRowMatrix::create(3, 3);
    let mut g = CompressedSparseRowMatrix::create(3, 3);
    for i in 0..3 {
        h.add_value(i, i, c(0.5, 0.0));
        for j in 0..3 {
            if (i, j) != (2, 0) {
                g.add_value(i, j, c(1.0 + i as f64, 0.1 * j as f64));
            }
        }
    }
    h.add_value(0, 1, c(-0.25, 0.0));
    (h, g)
}

fn entry(m: &CompressedSparseRowMatrix<Complex64>, row: usize, col: usize) -> Complex64 {
    let (values, cols) = m.get_row(row);
    values
        .iter()
        .zip(cols)
        .filter(|&(_, &c)| c == col)
        .fold(Complex64::default(), |acc, (&v, _)| acc + v)
}

/// Robin `q = g − αp` turns `H p = G q` into `(H + G·diag(α)) p = G g`:
/// column 2 of H gains α·(column 2 of G), other columns stay, g is stored.
/// (Before kwavers #1923 it overwrote H_22 with α.)
#[test]
fn test_robin_boundary_condition() {
    let mut manager = BemBoundaryManager::new();
    manager.add_robin(vec![(2, 0.5, c(3.0, 0.0))]);
    let (h0, mut g) = h_and_g();
    let mut h = h0.clone();
    let mut boundary_values = Array1::zeros([3]);

    manager
        .apply_all(&mut h, &mut g, &mut boundary_values, 1.0)
        .unwrap();

    for i in 0..3 {
        for j in 0..3 {
            let alpha = if j == 2 { 0.5 } else { 0.0 };
            let expected = entry(&h0, i, j) + entry(&g, i, j) * alpha;
            assert!((entry(&h, i, j) - expected).norm() < 1e-15, "H[{i},{j}]");
        }
    }
    assert_eq!(h.get_diagonal(2), Some(c(0.5, 0.0) + c(3.0, 0.2) * 0.5));
    assert_eq!(boundary_values[2], c(3.0, 0.0));
}

/// Surface radiation is the impedance Robin condition α = −ik, g = 0, and
/// `apply_all` gives the same unknown-column operator as
/// `assemble_bem_system` (one formulation for both entry points).
#[test]
fn test_radiation_boundary_condition() {
    let k = 2.0;
    let mut manager = BemBoundaryManager::new();
    manager.add_radiation(vec![0, 2]);
    let (h0, mut g) = h_and_g();
    let mut h = h0.clone();
    let mut boundary_values = Array1::from_elem([3], c(9.0, 9.0));

    manager
        .apply_all(&mut h, &mut g, &mut boundary_values, k)
        .unwrap();

    let (a, b) = manager.assemble_bem_system(&h0, &g, k).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let alpha = if j == 1 { c(0.0, 0.0) } else { c(0.0, -k) };
            let expected = entry(&h0, i, j) + entry(&g, i, j) * alpha;
            assert!((entry(&h, i, j) - expected).norm() < 1e-15, "H[{i},{j}]");
            if j != 1 {
                assert!((entry(&a, i, j) - expected).norm() < 1e-15, "A[{i},{j}]");
            }
        }
        assert_eq!(b[i], c(0.0, 0.0));
    }
    assert_eq!(boundary_values[0], c(0.0, 0.0));
    assert_eq!(boundary_values[1], c(9.0, 9.0));
}

#[test]
fn test_robin_rejects_out_of_range_node() {
    let mut manager = BemBoundaryManager::new();
    manager.add_robin(vec![(3, 0.5, c(1.0, 0.0))]);
    let (mut h, mut g) = h_and_g();
    let mut boundary_values = Array1::zeros([3]);
    let error = manager
        .apply_all(&mut h, &mut g, &mut boundary_values, 1.0)
        .unwrap_err();
    assert!(error.to_string().contains("node 3"), "{error}");
}
