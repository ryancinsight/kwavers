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

#[test]
fn continuous_linear_interface_is_a_fixed_point_of_coupling() {
    // #1419: the resampling kernel was a Gaussian 0.4 m wide on a 1 mm grid,
    // so it averaged the whole interface and moved a linear trace by up to 7.7
    // per call. Linear-reproducing weights keep any continuous linear field.
    let (grid, mesh) = overlapping_setup(10);
    let field = |x: [f64; 3]| 1.0 + 2.0e3 * x[0] + 3.0e3 * x[1] + 5.0e3 * x[2];
    let mut coupler = PstdSemCoupler::new(PstdSemCouplingConfig::default(), &grid, &mesh).unwrap();
    let mut pstd = Array3::<f64>::zeros((10, 10, 10));
    for i in 0..10 {
        for j in 0..10 {
            for k in 0..10 {
                let (x, y, z) = grid.indices_to_coordinates(i, j, k);
                pstd[[i, j, k]] = field([x, y, z]);
            }
        }
    }
    let mut sem: Vec<f64> = mesh.nodes.iter().map(|n| field(n.coordinates)).collect();
    let (pstd_before, sem_before) = (pstd.clone(), sem.clone());

    let residual = coupler
        .couple_fields(&mut pstd, &mut sem, &grid, &mesh)
        .unwrap();
    assert!(
        residual < 1e-9,
        "linear traces must agree: residual {residual}"
    );
    for (idx, &p) in pstd.indexed_iter() {
        assert!(
            (p - pstd_before[idx]).abs() < 1e-9,
            "PSTD trace moved at {idx:?}: {} -> {p}",
            pstd_before[idx]
        );
    }
    for (node, (&s, &before)) in sem.iter().zip(&sem_before).enumerate() {
        assert!(
            (s - before).abs() < 1e-9,
            "SEM node {node} moved: {before} -> {s}"
        );
    }
}

/// Coplanar SEM nodes on `z = 0`, an `n × n` lattice of spacing `spacing`.
fn planar_nodes(n: usize, spacing: f64) -> Vec<[f64; 3]> {
    (0..n)
        .flat_map(|i| (0..n).map(move |j| [i as f64 * spacing, j as f64 * spacing, 0.0]))
        .collect()
}

fn row_sums(weights: &leto::Array2<f64>) -> Vec<f64> {
    (0..weights.shape()[0])
        .map(|r| (0..weights.shape()[1]).map(|c| weights[[r, c]]).sum())
        .collect()
}

#[test]
fn coplanar_nodes_keep_partition_of_unity_off_the_plane() {
    // #1845: with the basis centred on the target, the pseudo-inverse's
    // minimum-norm fit gave row sums 1/(1 + (δ/h)²) = 0.8, 0.5, 0.2 for a
    // target δ = 0.5h, h, 2h off a plane of nodes.
    let h = 1.0e-3;
    let sources = planar_nodes(6, h);
    let linear = |p: [f64; 3]| 1.0 + 2.0e3 * p[0] - 3.0e3 * p[1];
    for delta in [0.5 * h, h, 2.0 * h] {
        let targets = [[2.3 * h, 2.6 * h, delta], [1.0 * h, 3.0 * h, -delta]];
        let w = super::interface::resampling_matrix(&targets, &sources, h).unwrap();
        for (row, sum) in row_sums(&w).into_iter().enumerate() {
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "δ = {delta:e}: row {row} sums to {sum}"
            );
            // A field linear in the plane is reproduced at the target's
            // in-plane position and extended as a constant along z.
            let got: f64 = (0..sources.len())
                .map(|c| w[[row, c]] * linear(sources[c]))
                .sum();
            let want = linear(targets[row]);
            assert!((got - want).abs() < 1e-9, "δ = {delta:e}: {got} vs {want}");
        }
    }
}

#[test]
fn coarse_nodes_keep_partition_of_unity() {
    // #1845: SEM node spacing 12h left a row sum of 0.116 under a kernel one
    // grid spacing wide.
    let h = 1.0e-3;
    let spacing = 12.0 * h;
    let sources = planar_nodes(4, spacing);
    let linear = |p: [f64; 3]| 4.0 - 1.0e3 * p[0] + 7.0e2 * p[1];
    let targets = [
        [0.5 * spacing, 0.5 * spacing, 0.0],
        [1.3 * spacing, 2.2 * spacing, 0.0],
        [0.1 * spacing, 1.7 * spacing, 0.5 * h],
    ];
    let w = super::interface::resampling_matrix(&targets, &sources, h).unwrap();
    for (row, sum) in row_sums(&w).into_iter().enumerate() {
        assert!((sum - 1.0).abs() < 1e-12, "row {row} sums to {sum}");
        let got: f64 = (0..sources.len())
            .map(|c| w[[row, c]] * linear(sources[c]))
            .sum();
        let want = linear(targets[row]);
        assert!((got - want).abs() < 1e-9, "row {row}: {got} vs {want}");
    }
}
