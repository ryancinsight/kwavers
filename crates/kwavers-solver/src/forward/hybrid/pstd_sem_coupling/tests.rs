use super::*;
use kwavers_grid::Grid;
use kwavers_mesh::TetrahedralMesh;
use leto::Array3;

#[test]
fn test_pstd_sem_coupling_creation() {
    let pstd_grid = Grid::new(16, 16, 16, 0.001, 0.001, 0.001).unwrap();

    let mut sem_mesh = TetrahedralMesh::new();
    for i in 8..16 {
        for j in 8..16 {
            for k in 8..16 {
                let (x, y, z) = pstd_grid.indices_to_coordinates(i, j, k);
                sem_mesh.add_node(
                    [x, y, z],
                    kwavers_mesh::tetrahedral::MeshBoundaryType::Interior,
                );
            }
        }
    }

    let config = PstdSemCouplingConfig::default();
    let solver = PstdSemSolver::new(config, pstd_grid, sem_mesh).unwrap();
    // Fresh solver: PSTD field is all-zero (16×16×16 grid), no convergence history.
    assert_eq!(
        solver.pstd_field().shape(),
        [16, 16, 16],
        "pstd_field must match 16×16×16 grid"
    );
    assert!(
        solver.pstd_field().iter().all(|&v| v == 0.0),
        "initial pstd_field must be all-zero"
    );
}

#[test]
fn test_spectral_coupling_convergence() {
    let pstd_grid = Grid::new(12, 12, 12, 0.001, 0.001, 0.001).unwrap();

    let mut sem_mesh = TetrahedralMesh::new();
    for i in 6..12 {
        for j in 6..12 {
            for k in 6..12 {
                let (x, y, z) = pstd_grid.indices_to_coordinates(i, j, k);
                sem_mesh.add_node(
                    [x, y, z],
                    kwavers_mesh::tetrahedral::MeshBoundaryType::Interior,
                );
            }
        }
    }

    let config = PstdSemCouplingConfig {
        projection_tolerance: 1e-10,
        ..Default::default()
    };

    let mut solver = PstdSemSolver::new(config, pstd_grid, sem_mesh).unwrap();
    let residual = solver.step().unwrap();

    assert!(residual >= 0.0, "Residual should be non-negative");
    assert!(
        !solver.convergence_history().is_empty(),
        "Should have convergence history"
    );
}

#[test]
fn test_interface_detection() {
    let pstd_grid = Grid::new(10, 10, 10, 0.001, 0.001, 0.001).unwrap();

    let mut sem_mesh = TetrahedralMesh::new();
    for i in 5..10 {
        for j in 5..10 {
            for k in 5..10 {
                let (x, y, z) = pstd_grid.indices_to_coordinates(i, j, k);
                sem_mesh.add_node(
                    [x, y, z],
                    kwavers_mesh::tetrahedral::MeshBoundaryType::Interior,
                );
            }
        }
    }

    let config = PstdSemCouplingConfig::default();
    let interface = SpectralCouplingInterface::new(&pstd_grid, &sem_mesh, &config);

    let interface = interface.unwrap();
    assert!(
        !interface.pstd_interface_points.is_empty(),
        "Should find interface points"
    );
    assert!(
        !interface.sem_interface_nodes.is_empty(),
        "Should find interface nodes"
    );
}

fn overlapping_setup(n: usize) -> (Grid, TetrahedralMesh) {
    let pstd_grid = Grid::new(n, n, n, 0.001, 0.001, 0.001).unwrap();
    let mut sem_mesh = TetrahedralMesh::new();
    for i in n / 2..n {
        for j in n / 2..n {
            for k in n / 2..n {
                let (x, y, z) = pstd_grid.indices_to_coordinates(i, j, k);
                sem_mesh.add_node(
                    [x, y, z],
                    kwavers_mesh::tetrahedral::MeshBoundaryType::Interior,
                );
            }
        }
    }
    (pstd_grid, sem_mesh)
}

#[test]
fn continuous_interface_is_a_fixed_point_of_coupling() {
    // #1419: the SEM pressure used to be added (+=) to the PSTD interface on
    // every call, so already-continuous fields grew 1 → 2 → 3 → …
    let (grid, mesh) = overlapping_setup(10);
    let mut coupler = PstdSemCoupler::new(PstdSemCouplingConfig::default(), &grid, &mesh).unwrap();
    let mut pstd = Array3::from_elem((10, 10, 10), 1.0);
    let mut sem = vec![1.0; mesh.nodes.len()];

    for _ in 0..5 {
        let residual = coupler
            .couple_fields(&mut pstd, &mut sem, &grid, &mesh)
            .unwrap();
        assert!(
            residual < 1e-12,
            "continuous traces must have zero residual"
        );
    }
    assert!(pstd.iter().all(|&p| (p - 1.0).abs() < 1e-12));
    assert!(sem.iter().all(|&s| (s - 1.0).abs() < 1e-12));
}

#[test]
fn coupling_exchanges_data_in_both_directions() {
    // #1419: `sem_field` was never written, so the coupling was one-way.
    let (grid, mesh) = overlapping_setup(10);
    let config = PstdSemCouplingConfig {
        stabilization_alpha: 0.0,
        ..Default::default()
    };
    let mut coupler = PstdSemCoupler::new(config, &grid, &mesh).unwrap();
    let mut pstd = Array3::from_elem((10, 10, 10), 1.0);
    let mut sem = vec![0.0; mesh.nodes.len()];

    let first = coupler
        .couple_fields(&mut pstd, &mut sem, &grid, &mesh)
        .unwrap();
    assert!((first - 1.0).abs() < 1e-12);
    for &node in &coupler.interface.sem_interface_nodes {
        assert!(
            (sem[node] - 0.5).abs() < 1e-12,
            "SEM node must receive PSTD data"
        );
    }
    for &(i, j, k) in &coupler.interface.pstd_interface_points {
        assert!((pstd[[i, j, k]] - 0.5).abs() < 1e-12);
    }

    let second = coupler
        .couple_fields(&mut pstd, &mut sem, &grid, &mesh)
        .unwrap();
    assert!(
        second < 1e-12,
        "one symmetric exchange makes the traces continuous"
    );
}
