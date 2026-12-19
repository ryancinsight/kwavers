use super::config::{FemHelmholtzConfig, FemPreconditionerType};
use super::core::FemHelmholtzSolver;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::error::{KwaversError, NumericalError};
use kwavers_grid::Grid;
use kwavers_math::fft::Complex64;
use kwavers_math::{complex_solve, CompressedSparseRowMatrix};
use kwavers_medium::HomogeneousMedium;
use kwavers_mesh::{MeshBoundaryType, TetrahedralMesh};
use leto::Array1;

fn medium_for(grid: &Grid) -> HomogeneousMedium {
    HomogeneousMedium::new(1000.0, SOUND_SPEED_WATER_SIM, 0.0, 0.0, grid)
}

fn build_helmholtz_solver(
    n: usize,
    h: f64,
    wavenumber: f64,
    tolerance: f64,
    max_iterations: usize,
    preconditioner: FemPreconditionerType,
    with_dirichlet: bool,
) -> FemHelmholtzSolver {
    let grid = Grid::new(n, n, n, h, h, h).unwrap();
    let medium = medium_for(&grid);
    let config = FemHelmholtzConfig {
        wavenumber,
        tolerance,
        max_iterations,
        preconditioner,
        radiation_boundary: true,
        ..Default::default()
    };
    let mut solver = FemHelmholtzSolver::from_grid(config, &grid).unwrap();
    let max_coord = (n - 1) as f64 * h;
    let eps = 1e-12 * max_coord.max(1.0);
    let mut rad_nodes = Vec::new();
    let mut dirichlet = Vec::new();
    for node in &solver.mesh().nodes {
        let [x, y, z] = node.coordinates;
        let on_boundary = x <= eps
            || y <= eps
            || z <= eps
            || (x - max_coord).abs() <= eps
            || (y - max_coord).abs() <= eps
            || (z - max_coord).abs() <= eps;
        if on_boundary {
            if with_dirichlet && x <= eps && y <= eps && z <= eps {
                dirichlet.push((node.index, Complex64::new(1.0, 0.25)));
            } else {
                rad_nodes.push(node.index);
            }
        }
    }
    solver.boundary_manager().add_radiation(rad_nodes);
    if !dirichlet.is_empty() {
        solver.boundary_manager().add_dirichlet(dirichlet);
    }
    solver.assemble_system(&medium).unwrap();
    let center = (n / 2) + n * ((n / 2) + n * (n / 2));
    solver
        .add_nodal_load(center, Complex64::new(2.0, -0.5))
        .unwrap();
    solver
}

fn relative_residual(solver: &FemHelmholtzSolver) -> f64 {
    let n = solver.system_matrix.rows;
    let b: Vec<Complex64> = solver.rhs().iter().copied().collect();
    let x: Vec<Complex64> = solver.solution().iter().copied().collect();
    let mut r = vec![Complex64::new(0.0, 0.0); n];
    for (row, ri) in r.iter_mut().enumerate() {
        let (vals, cols) = solver.system_matrix.get_row(row);
        let ax = vals
            .iter()
            .zip(cols.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&v, &c)| acc + v * x[c]);
        *ri = b[row] - ax;
    }
    let b_norm = b.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    let r_norm = r.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    r_norm / b_norm
}

fn relative_diff(a: &Array1<Complex64>, b: &Array1<Complex64>) -> f64 {
    let diff = a
        .iter()
        .zip(b.iter())
        .map(|(&ai, &bi)| (ai - bi).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let denom = b.iter().map(|bi| bi.norm_sqr()).sum::<f64>().sqrt();
    diff / denom
}

#[test]
fn sparse_bicgstab_matches_dense_oracle_for_all_preconditioners() {
    let tol = 1e-10;
    let reference_solver =
        build_helmholtz_solver(3, 0.5, 1.5, tol, 1000, FemPreconditionerType::None, true);
    let dense = reference_solver.system_matrix.to_dense_array().unwrap();
    let oracle = complex_solve(&dense, reference_solver.rhs()).unwrap();

    for precond in [
        FemPreconditionerType::None,
        FemPreconditionerType::Diagonal,
        FemPreconditionerType::ILU,
    ] {
        let mut solver = build_helmholtz_solver(3, 0.5, 1.5, tol, 1000, precond, true);
        let iters = solver.solve_system_with_iterations().unwrap();
        let res = relative_residual(&solver);
        let err = relative_diff(solver.solution(), &oracle);
        eprintln!(
            "3x3x3 k=1.5 {precond:?}: iters={iters}, rel_res={res:.3e}, oracle_diff={err:.3e}"
        );
        assert!(
            res <= tol,
            "{precond:?} residual {res:.3e} exceeded {tol:.3e}"
        );
        assert!(
            err < 1e-7,
            "{precond:?} oracle diff {err:.3e} exceeded 1e-7"
        );
    }
}

#[test]
fn sparse_bicgstab_converges_on_larger_3d_helmholtz_mesh_without_dense_solve() {
    let tol = 1e-8;
    for (n, k) in [(6_usize, 1.0_f64), (8_usize, 1.0_f64)] {
        let mut iter_counts = Vec::new();
        let mut solutions = Vec::new();
        for precond in [
            FemPreconditionerType::None,
            FemPreconditionerType::Diagonal,
            FemPreconditionerType::ILU,
        ] {
            let mut solver =
                build_helmholtz_solver(n, 1.0 / (n - 1) as f64, k, tol, 2000, precond, true);
            let iters = solver.solve_system_with_iterations().unwrap();
            let res = relative_residual(&solver);
            eprintln!(
                "{n}x{n}x{n} ({} DOFs) k={k} {precond:?}: iters={iters}, rel_res={res:.3e}",
                n * n * n
            );
            assert!(
                res <= tol,
                "{n}^3 {precond:?} residual {res:.3e} exceeded {tol:.3e}"
            );
            iter_counts.push(iters);
            solutions.push(solver.solution().clone());
        }
        for (idx, sol) in solutions.iter().enumerate().skip(1) {
            let diff = relative_diff(sol, &solutions[0]);
            assert!(
                diff < 1e-6,
                "{n}^3 precond[{idx}] diverged from None: {diff:.3e}"
            );
        }
        assert!(
            iter_counts[2] <= iter_counts[0],
            "expected ILU(0) ({}) <= unpreconditioned ({}) iterations on {n}^3",
            iter_counts[2],
            iter_counts[0]
        );
    }
}

#[test]
fn sparse_bicgstab_enforces_budget_and_validates_config() {
    let mut budget_solver =
        build_helmholtz_solver(6, 0.2, 1.0, 1e-12, 1, FemPreconditionerType::None, true);
    let err = budget_solver.solve_system().unwrap_err();
    assert!(
        matches!(
            err,
            KwaversError::Numerical(NumericalError::ConvergenceFailed { iterations: 1, .. })
        ),
        "unexpected error for max_iterations=1: {err:?}"
    );

    for bad_tol in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut solver = build_helmholtz_solver(
            3,
            0.5,
            1.0,
            bad_tol,
            100,
            FemPreconditionerType::Diagonal,
            true,
        );
        let err = solver.solve_system().unwrap_err();
        assert!(
            matches!(err, KwaversError::InvalidInput(_)),
            "tol={bad_tol}: {err:?}"
        );
    }

    let mut zero_iter_solver =
        build_helmholtz_solver(3, 0.5, 1.0, 1e-8, 0, FemPreconditionerType::Diagonal, true);
    assert!(matches!(
        zero_iter_solver.solve_system().unwrap_err(),
        KwaversError::InvalidInput(_)
    ));

    let mut empty_solver =
        FemHelmholtzSolver::new(FemHelmholtzConfig::default(), TetrahedralMesh::new());
    assert!(matches!(
        empty_solver.solve_system().unwrap_err(),
        KwaversError::InvalidInput(_)
    ));
}

#[test]
fn sparse_bicgstab_handles_zero_rhs_and_rejects_unassembled_singular_preconditioners() {
    let grid = Grid::new(3, 3, 3, 0.5, 0.5, 0.5).unwrap();
    let medium = medium_for(&grid);
    let mut zero_rhs = FemHelmholtzSolver::from_grid(
        FemHelmholtzConfig {
            wavenumber: 1.0,
            tolerance: 1e-10,
            max_iterations: 1,
            preconditioner: FemPreconditionerType::ILU,
            radiation_boundary: true,
            ..Default::default()
        },
        &grid,
    )
    .unwrap();
    zero_rhs.assemble_system(&medium).unwrap();
    zero_rhs.solve_system().unwrap();
    assert!(zero_rhs
        .solution()
        .iter()
        .all(|c| *c == Complex64::new(0.0, 0.0)));

    for precond in [FemPreconditionerType::Diagonal, FemPreconditionerType::ILU] {
        let mut mesh = TetrahedralMesh::new();
        let n0 = mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
        let n1 = mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
        let n2 = mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
        let n3 = mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);
        mesh.add_element([n0, n1, n2, n3], 0).unwrap();
        let mut solver = FemHelmholtzSolver::new(
            FemHelmholtzConfig {
                preconditioner: precond,
                ..Default::default()
            },
            mesh,
        );
        let err = solver.solve_system().unwrap_err();
        assert!(
            matches!(
                err,
                KwaversError::Numerical(NumericalError::SingularMatrix { .. })
            ),
            "expected SingularMatrix for unassembled {precond:?}, got {err:?}"
        );
    }
}

#[test]
fn sparse_bicgstab_handles_unsorted_and_duplicate_csr_entries() {
    // 3x3 CSR with out-of-order columns and duplicate diagonal/off-diagonal entries.
    let values = vec![
        Complex64::new(2.0, 0.5),
        Complex64::new(-0.5, 0.1),
        Complex64::new(2.0, -0.5), // duplicate (0, 0) -> 4.0
        Complex64::new(-0.5, 0.0),
        Complex64::new(3.0, 0.2),
        Complex64::new(-0.2, 0.3),
        Complex64::new(1.0, -0.1), // duplicate (1, 1) -> 4.0 + 0.1i
        Complex64::new(-0.3, -0.1),
        Complex64::new(5.0, -0.4),
    ];
    let col_indices = vec![0, 2, 0, 2, 1, 0, 1, 1, 2];
    let row_pointers = vec![0, 3, 7, 9];
    let matrix = CompressedSparseRowMatrix::new(3, 3, values, col_indices, row_pointers, 9);
    let rhs = Array1::from_vec(
        3,
        vec![
            Complex64::new(1.0, 0.2),
            Complex64::new(-0.5, 1.5),
            Complex64::new(2.0, -0.3),
        ],
    )
    .unwrap();
    let dense = matrix.to_dense_array().unwrap();
    let oracle = complex_solve(&dense, &rhs).unwrap();

    for precond in [
        FemPreconditionerType::None,
        FemPreconditionerType::Diagonal,
        FemPreconditionerType::ILU,
    ] {
        let mut mesh = TetrahedralMesh::new();
        for i in 0..3 {
            mesh.add_node([i as f64, 0.0, 0.0], MeshBoundaryType::Interior);
        }
        let mut solver = FemHelmholtzSolver::new(
            FemHelmholtzConfig {
                tolerance: 1e-12,
                max_iterations: 50,
                preconditioner: precond,
                ..Default::default()
            },
            mesh,
        );
        solver.system_matrix = matrix.clone();
        solver.rhs = rhs.clone();
        solver.solve_system().unwrap();
        let diff = relative_diff(solver.solution(), &oracle);
        assert!(diff < 1e-10, "{precond:?} duplicate-CSR diff {diff:.3e}");
    }
}
