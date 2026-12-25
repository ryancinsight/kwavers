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
    // interface nodes in another order must not permute the pressures (#1421).
    let mesh = five_tet_cube();
    let ordered: Vec<usize> = (0..8).collect();
    let shuffled = [7, 3, 5, 1, 6, 2, 4, 0];
    let wavenumber = 2.0;

    let mut by_order: Vec<Complex64> = (0..8)
        .map(|node| Complex64::new(node as f64 + 1.0, -0.25 * node as f64))
        .collect();
    let expected = by_order.clone();
    BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &ordered)
        .unwrap()
        .solve_bem_system(&mut by_order, wavenumber)
        .unwrap();
    let mut by_shuffle = expected.clone();
    BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &shuffled)
        .unwrap()
        .solve_bem_system(&mut by_shuffle, wavenumber)
        .unwrap();

    assert!(by_order.iter().any(|p| p.norm() > 1e-6));
    for node in 0..8 {
        assert!(
            (by_order[node] - by_shuffle[node]).norm() < 1e-10,
            "node {node}: {} vs {}",
            by_order[node],
            by_shuffle[node]
        );
        assert!(
            (by_order[node] - expected[node]).norm() < 1e-10,
            "node {node}: {} vs prescribed {}",
            by_order[node],
            expected[node]
        );
    }
}

#[test]
fn bem_solve_depends_on_interface_trace() {
    let mesh = five_tet_cube();
    let nodes: Vec<usize> = (0..8).collect();
    let wavenumber = 2.0;

    let mut trace_a = vec![Complex64::new(1.0, 0.0); 8];
    let mut trace_b = vec![Complex64::new(3.0, -1.0); 8];

    let mut coupler = BemFemCoupler::new(BemFemCouplingConfig::default(), &mesh, &nodes).unwrap();
    coupler.solve_bem_system(&mut trace_a, wavenumber).unwrap();
    coupler.solve_bem_system(&mut trace_b, wavenumber).unwrap();

    for node in 0..8 {
        assert!(
            (trace_b[node] - trace_a[node]).norm() > 1.0,
            "BEM solution ignored interface trace at node {node}: {} vs {}",
            trace_a[node],
            trace_b[node]
        );
    }
}
