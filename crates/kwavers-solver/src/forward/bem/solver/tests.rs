use super::*;
use crate::forward::bem::field::BemSolution;
use kwavers_math::fft::Complex64;
use kwavers_mesh::tetrahedral::{MeshBoundaryType, TetrahedralMesh};
use leto::Array1;

fn create_test_mesh() -> TetrahedralMesh {
    let mut mesh = TetrahedralMesh::new();
    let n0 = mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n1 = mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n2 = mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
    let n3 = mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);
    mesh.add_element([n0, n1, n2, n3], 0).unwrap();
    mesh
}

#[test]
fn test_bem_solver_creation() {
    let config = BemConfig::default();
    let mesh = create_test_mesh();
    let solver = BemSolver::from_mesh(config, &mesh).unwrap();

    assert_eq!((solver.vertices.len()), 4);
    assert!(solver.boundary_manager_ref().is_empty());
    assert!(solver.cbie.is_none());
    assert!(solver.rigid_system.is_none());
}

#[test]
fn test_bem_system_assembly() {
    let config = BemConfig::default();
    let mesh = create_test_mesh();
    let mut solver = BemSolver::from_mesh(config, &mesh).unwrap();

    solver.assemble_system().unwrap();

    let cbie = &solver.cbie.as_ref().unwrap().value;
    let (h, g) = (&cbie.h, &cbie.g);

    // The free term at a corner of the tetrahedron is its interior
    // solid-angle fraction Ω/(4π), not ½ (rigid-body identity, kwavers
    // #1881); the flat self elements add nothing to the diagonal. Ω from
    // Van Oosterom & Strackee (1983).
    use crate::forward::bem::geometry::{cross, dot, sub};
    let v = &solver.vertices;
    for i in 0..4 {
        let e: Vec<[f64; 3]> = (0..4)
            .filter(|&j| j != i)
            .map(|j| sub(v[j], v[i]))
            .collect();
        let l: Vec<f64> = e.iter().map(|&a| dot(a, a).sqrt()).collect();
        let num = dot(e[0], cross(e[1], e[2])).abs();
        let den = l[0] * l[1] * l[2]
            + dot(e[0], e[1]) * l[2]
            + dot(e[0], e[2]) * l[1]
            + dot(e[1], e[2]) * l[0];
        let fraction = 2.0 * num.atan2(den) / (4.0 * std::f64::consts::PI);
        let diag = h.get_diagonal(i).expect("Diagonal should exist");
        assert!(
            (diag.re - fraction).abs() < 1e-6,
            "H[{i},{i}] = {diag} vs {fraction}"
        );
    }

    for i in 0..4 {
        let diag = g.get_diagonal(i).expect("Diagonal should exist");
        assert!(diag.norm() > 1e-6, "Diagonal G should be non-zero");
    }
}

#[test]
fn test_bem_boundary_conditions() {
    let config = BemConfig::default();
    let mesh = create_test_mesh();
    let mut solver = BemSolver::from_mesh(config, &mesh).unwrap();

    {
        let bc_manager = solver.boundary_manager();
        bc_manager.add_dirichlet(vec![(0, Complex64::new(1.0, 0.0))]);
        bc_manager.add_radiation(vec![1, 2, 3]);
    }

    assert_eq!(solver.boundary_manager_ref().len(), 2);

    solver.assemble_system().unwrap();
    let solution = solver.solve(1.0, None).unwrap();

    assert_eq!((solution.boundary_pressure.len()), 4);
    assert_eq!((solution.boundary_velocity.len()), 4);
    assert_eq!(solution.wavenumber, 1.0);
}

#[test]
fn test_compute_scattered_field() {
    let config = BemConfig::default();
    let mesh = create_test_mesh();
    let solver = BemSolver::from_mesh(config, &mesh).unwrap();

    let n = solver.vertices.len();
    let boundary_pressure = Array1::from_elem(n, Complex64::new(1.0, 0.0));
    let boundary_velocity = Array1::from_elem(n, Complex64::new(0.0, 0.0));

    let solution = BemSolution {
        boundary_pressure,
        boundary_velocity,
        wavenumber: 1.0,
    };

    let points = Array1::from_vec(1, vec![[2.0, 2.0, 2.0]]).unwrap();
    let field = solver.compute_scattered_field(&points, &solution).unwrap();

    assert_eq!((field.len()), 1);
    assert!(field[0].norm() > 1e-10, "Field should be non-zero");
}

/// The simulation dispatch's problem: the surface of a 6³ grid box with one
/// Dirichlet node and radiation conditions elsewhere, solved by GMRES to the
/// dispatch tolerance 5e-4 (the old conjugate-gradient loop returned its last
/// iterate here without a convergence check, kwavers #1409).
#[test]
fn test_grid_box_dirichlet_radiation_solve_converges() {
    let grid = kwavers_grid::Grid::new(6, 6, 6, 1e-3, 1e-3, 1e-3).unwrap();
    let mesh = TetrahedralMesh::from_grid_vertices(&grid).unwrap();
    let k = 2.0 * std::f64::consts::PI * 5e4 / 1500.0;
    let config = BemConfig {
        wavenumber: k,
        tolerance: 5e-4,
        ..BemConfig::default()
    };
    let mut solver = BemSolver::from_mesh(config, &mesh).unwrap();
    let n = solver.vertices.len();
    solver
        .boundary_manager()
        .add_dirichlet(vec![(0, Complex64::new(1.0, 0.0))]);
    solver.boundary_manager().add_radiation((1..n).collect());
    let solution = solver.solve(k, None).unwrap();
    assert!(solution.boundary_pressure.iter().all(|p| p.is_finite()));
    assert_eq!(solution.boundary_pressure[0], Complex64::new(1.0, 0.0));
}

/// Dirichlet node 0 and radiation elsewhere on the unit tetrahedron, solved
/// directly at `k`.
fn tetrahedron_solve(solver: &mut BemSolver, k: f64) -> Array1<Complex64> {
    solver.solve(k, None).unwrap().boundary_pressure
}

/// The unit tetrahedron with a fixed node order (`from_mesh` numbers the
/// nodes in hash-map order, which differs between solvers).
fn tetrahedron_solver() -> BemSolver {
    let config = BemConfig {
        use_direct_solver: true,
        ..BemConfig::default()
    };
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let mut solver = BemSolver::new(config, vertices, triangles).unwrap();
    let bc = solver.boundary_manager();
    bc.add_dirichlet(vec![(0, Complex64::new(1.0, 0.0))]);
    bc.add_radiation(vec![1, 2, 3]);
    solver
}

/// A frequency sweep on one solver gives the same pressures as a fresh
/// solver at each wavenumber: the cached H and G are keyed by the
/// wavenumber they were assembled at (kwavers #1910; before the fix the
/// second solve reused the k = 1 operators, off by order one).
#[test]
fn solve_at_a_new_wavenumber_reassembles() {
    let mut sweep = tetrahedron_solver();
    for k in [1.0, 3.0, 1.0] {
        let swept = tetrahedron_solve(&mut sweep, k);
        let fresh = tetrahedron_solve(&mut tetrahedron_solver(), k);
        let diff = swept
            .iter()
            .zip(fresh.iter())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(
            diff < 1e-12,
            "k = {k}: sweep differs from fresh by {diff:.2e}"
        );
    }
}

/// The same for the cached Burton–Miller system of the rigid solve when the
/// caller changes `config.wavenumber` between solves (kwavers #1910).
#[test]
fn solve_rigid_at_a_new_wavenumber_reassembles() {
    use crate::forward::bem::burton_miller::test_mesh::icosphere;
    let rigid = |solver: &mut BemSolver, k: f64| {
        solver.config.wavenumber = k;
        let field = solver
            .solve_rigid_incident(|x, n| {
                let p = Complex64::new(0.0, k * x[2]).exp();
                (p, p * Complex64::new(0.0, k * n[2]))
            })
            .unwrap();
        field.pressure
    };
    let fresh_solver = || {
        let (vertices, triangles) = icosphere(0);
        let config = BemConfig {
            use_direct_solver: true,
            ..BemConfig::default()
        };
        BemSolver::new(config, vertices, triangles).unwrap()
    };
    let mut sweep = fresh_solver();
    for k in [1.0, 2.5] {
        let swept = rigid(&mut sweep, k);
        let fresh = rigid(&mut fresh_solver(), k);
        let diff = swept
            .iter()
            .zip(&fresh)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(
            diff < 1e-12,
            "k = {k}: sweep differs from fresh by {diff:.2e}"
        );
    }
}

/// Editing the public mesh in place reassembles as well: the caches are
/// keyed by the mesh they were built on. Scaling the tetrahedron by 2 after
/// a solve gives the pressures of a fresh solver on the scaled mesh; before
/// the mesh was part of the key the second solve reused the unit
/// tetrahedron's H and G.
#[test]
fn solve_after_a_mesh_edit_reassembles() {
    let k = 1.0;
    let scale_mesh = |solver: &mut BemSolver| {
        for v in &mut solver.vertices {
            *v = v.map(|c| 2.0 * c);
        }
    };
    let mut edited = tetrahedron_solver();
    tetrahedron_solve(&mut edited, k);
    scale_mesh(&mut edited);
    let swept = tetrahedron_solve(&mut edited, k);
    let mut fresh = tetrahedron_solver();
    scale_mesh(&mut fresh);
    let reference = tetrahedron_solve(&mut fresh, k);
    let diff = swept
        .iter()
        .zip(reference.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max);
    assert!(diff < 1e-12, "edited mesh differs from fresh by {diff:.2e}");
}

/// The unit cube split into five tetrahedra (every node on the boundary).
fn five_tet_cube() -> TetrahedralMesh {
    let mut mesh = TetrahedralMesh::new();
    for z in [0.0, 1.0] {
        for y in [0.0, 1.0] {
            for x in [0.0, 1.0] {
                mesh.add_node([x, y, z], MeshBoundaryType::Interior);
            }
        }
    }
    for tet in [
        [0, 1, 2, 4],
        [1, 3, 2, 7],
        [1, 4, 5, 7],
        [2, 4, 7, 6],
        [1, 2, 4, 7],
    ] {
        mesh.add_element(tet, 0).unwrap();
    }
    mesh
}

/// Two solvers built from equal meshes (whose face hash maps iterate in
/// different orders) number their nodes and triangles identically: local
/// nodes are the boundary nodes in ascending global index, and every face
/// is wound outward. `from_mesh` used to number nodes in hash-map order
/// (kwavers #1916).
#[test]
fn from_mesh_numbers_nodes_deterministically() {
    use crate::forward::bem::geometry::{cross, dot, sub};
    let solvers: Vec<BemSolver> = (0..4)
        .map(|_| BemSolver::from_mesh(BemConfig::default(), &five_tet_cube()).unwrap())
        .collect();
    let mesh = five_tet_cube();
    let expected: Vec<[f64; 3]> = mesh.nodes.iter().map(|n| n.coordinates).collect();
    for solver in &solvers {
        assert_eq!(solver.vertices, expected);
        assert_eq!(solver.triangles, solvers[0].triangles);
        assert_eq!(solver.triangles.len(), 12);
        for (g, _) in expected.iter().enumerate() {
            assert_eq!(solver.local_index(g), Some(g));
        }
        for &[a, b, c] in &solver.triangles {
            let v = &solver.vertices;
            let normal = cross(sub(v[b], v[a]), sub(v[c], v[a]));
            assert!(dot(normal, sub(v[a], [0.5; 3])) > 0.0, "inward face");
        }
    }
}
