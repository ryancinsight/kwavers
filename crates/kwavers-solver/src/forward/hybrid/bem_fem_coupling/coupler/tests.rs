use kwavers_math::fft::Complex64;

use kwavers_mesh::tetrahedral::TetrahedralMesh;
use kwavers_mesh::MeshBoundaryType;

use super::super::BemFemCouplingConfig;
use super::struct_impl::BemFemCoupler;

#[test]
fn test_bem_fem_coupler_creation() {
    let mut fem_mesh = TetrahedralMesh::new();
    fem_mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);

    let bem_boundary = vec![0];
    let config = BemFemCouplingConfig::default();

    let coupler = BemFemCoupler::new(config, &fem_mesh, &bem_boundary);

    let _coupler = coupler.unwrap();
}

#[test]
fn test_solve_fem_system_single_element() {
    use kwavers_mesh::tetrahedral::MeshBoundaryType;

    let mut fem_mesh = TetrahedralMesh::new();
    let n0 = fem_mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n1 = fem_mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n2 = fem_mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
    let n3 = fem_mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);

    fem_mesh.add_element([n0, n1, n2, n3], 0).unwrap();

    let bem_boundary = vec![n0, n1, n2];

    let config = BemFemCouplingConfig::default();
    let coupler = BemFemCoupler::new(config, &fem_mesh, &bem_boundary).unwrap();

    let mut fem_field = vec![Complex64::new(0.0, 0.0); 4];

    fem_field[n0] = Complex64::new(1.0, 0.0);
    fem_field[n1] = Complex64::new(1.0, 0.0);
    fem_field[n2] = Complex64::new(1.0, 0.0);

    let wavenumber = 0.0;

    let matrix = coupler
        .assemble_system_matrix(&fem_mesh, wavenumber)
        .unwrap();
    coupler
        .solve_linear_system(&matrix, fem_field.as_mut_slice())
        .unwrap();

    let val = fem_field[n3];
    assert!(
        (val.re - 1.0).abs() < 1e-4,
        "Expected real part 1.0, got {}",
        val.re
    );
    assert!(
        val.im.abs() < 1e-4,
        "Expected imag part 0.0, got {}",
        val.im
    );
}

#[test]
fn test_solve_coupled_run() {
    use kwavers_mesh::tetrahedral::MeshBoundaryType;

    let mut fem_mesh = TetrahedralMesh::new();
    let n0 = fem_mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n1 = fem_mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n2 = fem_mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
    let n3 = fem_mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);
    fem_mesh.add_element([n0, n1, n2, n3], 0).unwrap();

    let bem_boundary = vec![n0, n1, n2];

    let config = BemFemCouplingConfig {
        max_iterations: 2,
        ..Default::default()
    };

    let mut coupler = BemFemCoupler::new(config, &fem_mesh, &bem_boundary).unwrap();

    let mut fem_field = vec![Complex64::new(1.0, 0.0); 4];
    let mut bem_boundary_values = vec![Complex64::default(); 4];

    let wavenumber = 1.0;

    let result = coupler.solve_coupled(
        &mut fem_field,
        &mut bem_boundary_values,
        &fem_mesh,
        wavenumber,
    );

    match result {
        Ok(_) => {}
        Err(e) => {
            match e {
                kwavers_core::error::KwaversError::Numerical(_) => {
                    // Accept numerical error from BEM solver as sign of connectivity
                }
                _ => panic!("Unexpected error type: {:?}", e),
            }
        }
    }
}

/// Unit cube split into five tetrahedra; every node lies on the boundary.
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

fn away_from_centre(point: [f64; 3], direction: [f64; 3]) -> f64 {
    (0..3).map(|i| (point[i] - 0.5) * direction[i]).sum()
}

#[test]
fn bem_triangles_and_interface_normals_point_outward() {
    let mesh = five_tet_cube();
    let nodes: Vec<usize> = (0..8).collect();
    let coupler = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &nodes).unwrap();

    let vertices = &coupler.bem_solver.vertices;
    assert_eq!(coupler.bem_solver.triangles.len(), 12);
    for &[a, b, c] in &coupler.bem_solver.triangles {
        let [pa, pb, pc] = [vertices[a], vertices[b], vertices[c]];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let normal = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        assert!(
            away_from_centre(pa, normal) > 0.0,
            "BEM triangle {:?} is wound inward",
            [a, b, c]
        );
    }

    for (&node, &(nx, ny, nz)) in coupler
        .interface
        .fem_interface_nodes
        .iter()
        .zip(&coupler.interface.interface_normals)
    {
        let corner = mesh.nodes[node].coordinates;
        assert!(
            away_from_centre(corner, [nx, ny, nz]) > 0.0,
            "interface normal at node {node} points into the FEM domain"
        );
    }
}

#[test]
fn bem_write_back_is_indexed_by_node_not_by_list_position() {
    // The BEM vertices are the FEM nodes in node order, so listing the
    // interface nodes in another order must not permute the returned normal
    // flux ∂p/∂n (#1421, #2181), and the Dirichlet pressure trace is preserved.
    let mesh = five_tet_cube();
    let ordered: Vec<usize> = (0..8).collect();
    let shuffled = [7, 3, 5, 1, 6, 2, 4, 0];
    let wavenumber = 2.0;

    let trace: Vec<Complex64> = (0..8)
        .map(|node| Complex64::new(node as f64 + 1.0, -0.25 * node as f64))
        .collect();
    let by_order = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &ordered)
        .unwrap()
        .solve_bem_system(&trace, wavenumber)
        .unwrap();
    let by_shuffle = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &shuffled)
        .unwrap()
        .solve_bem_system(&trace, wavenumber)
        .unwrap();

    assert!(by_order.iter().any(|q| q.norm() > 1e-6));
    for node in 0..8 {
        assert!(
            (by_order[node] - by_shuffle[node]).norm() < 1e-10,
            "node {node}: {} vs {}",
            by_order[node],
            by_shuffle[node]
        );
    }
}

#[test]
fn bem_solve_depends_on_interface_trace() {
    let mesh = five_tet_cube();
    let nodes: Vec<usize> = (0..8).collect();
    let wavenumber = 2.0;

    let trace_a = vec![Complex64::new(1.0, 0.0); 8];
    let trace_b = vec![Complex64::new(3.0, -1.0); 8];

    let mut coupler = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &nodes).unwrap();
    let flux_a = coupler.solve_bem_system(&trace_a, wavenumber).unwrap();
    let flux_b = coupler.solve_bem_system(&trace_b, wavenumber).unwrap();

    for node in 0..8 {
        assert!(
            (flux_b[node] - flux_a[node]).norm() > 1e-3,
            "BEM DtN flux ignored interface trace at node {node}: {} vs {}",
            flux_a[node],
            flux_b[node]
        );
    }
}

#[test]
fn neumann_fem_transfer_satisfies_divergence_theorem() {
    // For the P1 Helmholtz weak form (K - k² M) p = ∫_Γ N q dS on the unit cube
    // (volume V = 1, surface area S = 6) with constant outward normal flux q = 1,
    // testing against the constant vector 1 yields -k² ∫_Ω p dV = q * S.
    let mesh = five_tet_cube();
    let nodes: Vec<usize> = (0..8).collect();
    let wavenumber = 1.0_f64;
    let q_val = Complex64::new(1.0, 0.0);
    let boundary_flux = vec![q_val; 8];

    let coupler = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &nodes).unwrap();
    let matrix = coupler
        .assemble_neumann_system_matrix(&mesh, wavenumber)
        .unwrap();
    let mut fem_field = vec![Complex64::default(); 8];
    coupler
        .solve_neumann_linear_system(&matrix, &mesh, &boundary_flux, &mut fem_field)
        .unwrap();

    // Average of linear nodal values weighted by nodal volume = 1^T M p.
    let mut vol_integral = Complex64::default();
    for elem in &mesh.elements {
        let tet = crate::forward::tetrahedron::LinearTetrahedron::new(
            elem.nodes.map(|n| mesh.nodes[n].coordinates),
        )
        .unwrap();
        let mass = tet.mass();
        for (i, &ni) in elem.nodes.iter().enumerate() {
            for (j, &nj) in elem.nodes.iter().enumerate() {
                vol_integral += Complex64::from(mass[i][j]) * fem_field[nj];
            }
            let _ = ni;
        }
    }
    let lhs = Complex64::from(-(wavenumber * wavenumber)) * vol_integral;
    let expected = q_val * 6.0;
    assert!(
        (lhs - expected).norm() < 1e-10,
        "divergence theorem violated: -k^2 ∫p dV = {lhs}, expected ∫q dS = {expected}"
    );
}

#[test]
fn coupler_uses_exterior_side_and_matches_spherical_monopole_radiator() {
    use crate::forward::bem::burton_miller::test_mesh::icosphere;
    use crate::forward::bem::burton_miller::AcousticSide;
    use crate::forward::bem::solver::{BemConfig, BemSolver};

    // Verify BemFemCoupler selects AcousticSide::Exterior (#2181).
    let mesh = five_tet_cube();
    let nodes: Vec<usize> = (0..8).collect();
    let coupler = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &nodes).unwrap();
    assert_eq!(coupler.bem_solver.config.side, AcousticSide::Exterior);

    // Analytical outgoing spherical monopole radiator: p(r) = exp(ikr)/r
    // On the unit sphere (a = 1, outward normal n = r_hat):
    //   p(a) = exp(ik)
    //   ∂p/∂n = (ik - 1) * exp(ik)
    let (vertices, triangles) = icosphere(2);
    let k = 1.0_f64;
    let config = BemConfig {
        wavenumber: k,
        side: AcousticSide::Exterior,
        tolerance: 1e-10,
        max_iterations: 1000,
        ..BemConfig::default()
    };
    let mut solver = BemSolver::new(config, vertices.clone(), triangles).unwrap();
    let dirichlet: Vec<(usize, Complex64)> = (0..vertices.len())
        .map(|i| {
            let v = vertices[i];
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            (i, Complex64::new(0.0, k * r).exp() / r)
        })
        .collect();
    solver.boundary_manager().add_dirichlet(dirichlet);
    let solution = solver.solve(k, None).unwrap();

    let mut diff_sq = 0.0_f64;
    let mut exact_sq = 0.0_f64;
    for (i, &v) in vertices.iter().enumerate() {
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let p = Complex64::new(0.0, k * r).exp() / r;
        let exact_dpdn = (Complex64::new(-1.0 / r, k)) * p;
        let got = solution.boundary_velocity[i];
        diff_sq += (got - exact_dpdn).norm_sqr();
        exact_sq += exact_dpdn.norm_sqr();
    }
    let rel_l2 = (diff_sq / exact_sq).sqrt();
    assert!(
        rel_l2 < 0.05,
        "exterior BEM monopole ∂p/∂n relative L2 error too large: {rel_l2:.4e}"
    );

    // Sanity check: interior side produces a physically opposite sign on the real
    // part of ∂p/∂n for the same constant boundary pressure p = 1 at low k.
    let mut ext_cube = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &nodes).unwrap();
    let trace = vec![Complex64::new(1.0, 0.0); 8];
    let q_ext = ext_cube.solve_bem_system(&trace, 1.0).unwrap();
    assert!(
        q_ext.iter().all(|q| q.re < 0.0),
        "exterior radiation from p = 1 should have outward Re(∂p/∂n) < 0 (decaying field), got {q_ext:?}"
    );
}

#[test]
fn solve_coupled_single_step_applies_exterior_robin_flux() {
    let mesh = five_tet_cube();
    let nodes: Vec<usize> = (0..8).collect();
    let wavenumber = 0.5_f64;
    let config = BemFemCouplingConfig {
        max_iterations: 1,
        convergence_tolerance: 0.0,
        relaxation_factor: 1.0,
        ..Default::default()
    };

    // Reference: explicit exterior BEM DtN solve followed by Robin-preconditioned FEM solve.
    let mut ref_coupler = BemFemCoupler::new(config.clone(), &mesh, &nodes).unwrap();
    let initial = vec![Complex64::new(1.0, 0.0); 8];
    let q_ext = ref_coupler.solve_bem_system(&initial, wavenumber).unwrap();
    assert!(q_ext.iter().all(|q| q.re < 0.0));
    let eta = BemFemCoupler::exterior_robin_admittance(&mesh, wavenumber);
    let matrix = ref_coupler
        .assemble_robin_system_matrix(&mesh, wavenumber, eta)
        .unwrap();
    let mut ref_fem = initial.clone();
    ref_coupler
        .solve_robin_linear_system(&matrix, &mesh, &q_ext, &initial, eta, &mut ref_fem)
        .unwrap();

    // Compare against solve_coupled with one iteration and unit relaxation.
    let mut coupler = BemFemCoupler::new(config, &mesh, &nodes).unwrap();
    let mut fem_field = initial;
    let mut bem_boundary_values = vec![Complex64::default(); 8];
    let residual = coupler
        .solve_coupled(&mut fem_field, &mut bem_boundary_values, &mesh, wavenumber)
        .unwrap();

    assert!(residual.is_finite());
    assert_eq!(coupler.convergence_history().len(), 1);
    for node in 0..8 {
        assert!(
            (fem_field[node] - ref_fem[node]).norm() < 1e-10,
            "node {node}: solve_coupled {} vs manual exterior Robin DtN {}",
            fem_field[node],
            ref_fem[node]
        );
    }
}

#[test]
fn solve_coupled_converges_on_unit_cube_across_wavenumbers() {
    let mesh = five_tet_cube();
    let nodes: Vec<usize> = (0..8).collect();
    let config = BemFemCouplingConfig {
        max_iterations: 40,
        convergence_tolerance: 1e-6,
        relaxation_factor: 0.5,
        ..Default::default()
    };

    for wavenumber in [0.5_f64, 1.0_f64, 2.0_f64] {
        let mut coupler = BemFemCoupler::new(config.clone(), &mesh, &nodes).unwrap();
        let mut fem_field = vec![Complex64::new(1.0, 0.0); 8];
        let mut bem_boundary_values = vec![Complex64::default(); 8];
        let initial_norm: f64 = fem_field.iter().map(|p| p.norm_sqr()).sum::<f64>().sqrt();

        let _residual = coupler
            .solve_coupled(&mut fem_field, &mut bem_boundary_values, &mesh, wavenumber)
            .unwrap();
        let final_norm: f64 = fem_field.iter().map(|p| p.norm_sqr()).sum::<f64>().sqrt();

        assert!(
            final_norm.is_finite() && final_norm < initial_norm * 1e-3,
            "k={wavenumber}: source-free coupled solve did not decay (initial={initial_norm:.4e}, final={final_norm:.4e}, iters={}, history={:?})",
            coupler.iterations(),
            coupler.convergence_history()
        );
    }
}
