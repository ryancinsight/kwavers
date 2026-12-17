use super::mesh::TetrahedralMesh;
use super::types::MeshBoundaryType;
use kwavers_grid::Grid;

#[test]
fn tetrahedron_volume_unit_is_one_sixth() {
    let mut mesh = TetrahedralMesh::new();
    let n0 = mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n1 = mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n2 = mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
    let n3 = mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);
    let e0 = mesh.add_element([n0, n1, n2, n3], 0).unwrap();
    let vol = mesh.elements[e0].volume;
    assert!((vol - 1.0 / 6.0).abs() < 1e-12);
}

#[test]
fn point_location_barycentric_is_correct() {
    let mut mesh = TetrahedralMesh::new();
    let n0 = mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n1 = mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n2 = mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
    let n3 = mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);
    mesh.add_element([n0, n1, n2, n3], 0).unwrap();

    let inside = mesh.locate_point([0.1, 0.1, 0.1]);
    assert_eq!(inside, vec![0]);

    let on_face = mesh.locate_point([0.3, 0.3, 0.0]);
    assert_eq!(on_face, vec![0]);

    let outside = mesh.locate_point([1.0, 1.0, 1.0]);
    assert!(outside.is_empty());
}

#[test]
fn adjacency_is_symmetric_for_shared_face() {
    let mut mesh = TetrahedralMesh::new();
    let n0 = mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n1 = mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n2 = mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
    let n3 = mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);
    let n4 = mesh.add_node([0.0, 0.0, -1.0], MeshBoundaryType::Interior);
    let e0 = mesh.add_element([n0, n1, n2, n3], 0).unwrap();
    let e1 = mesh.add_element([n0, n1, n2, n4], 0).unwrap();

    assert!(mesh.adjacency[e0].contains(&e1));
    assert!(mesh.adjacency[e1].contains(&e0));
}

#[test]
fn non_manifold_face_is_rejected() {
    let mut mesh = TetrahedralMesh::new();
    let n0 = mesh.add_node([0.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n1 = mesh.add_node([1.0, 0.0, 0.0], MeshBoundaryType::Interior);
    let n2 = mesh.add_node([0.0, 1.0, 0.0], MeshBoundaryType::Interior);
    let n3 = mesh.add_node([0.0, 0.0, 1.0], MeshBoundaryType::Interior);
    let n4 = mesh.add_node([0.0, 0.0, -1.0], MeshBoundaryType::Interior);
    let n5 = mesh.add_node([0.0, 0.0, 2.0], MeshBoundaryType::Interior);

    mesh.add_element([n0, n1, n2, n3], 0).unwrap();
    mesh.add_element([n0, n1, n2, n4], 0).unwrap();
    let err = mesh.add_element([n0, n1, n2, n5], 0).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("Non-manifold face encountered"));
}

#[test]
fn structured_grid_tetrahedralization_preserves_volume_and_counts() {
    let grid = Grid::new(3, 2, 2, 0.5, 2.0, 3.0).unwrap();

    let mesh = TetrahedralMesh::from_grid_vertices(&grid).unwrap();
    let stats = mesh.statistics();

    assert_eq!(stats.num_nodes, 12);
    assert_eq!(stats.num_elements, 12);
    assert_eq!(stats.num_boundary_faces, 20);
    assert!((stats.total_volume - 6.0).abs() < 1e-12);
    for element in &mesh.elements {
        assert!((element.volume - 0.5).abs() < 1e-12);
        assert!(element.quality > 0.0);
    }
    assert_eq!(mesh.nodes[0].coordinates, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.nodes[11].coordinates, [1.0, 2.0, 3.0]);
}

#[test]
fn structured_grid_tetrahedralization_rejects_non_volume_grid() {
    let grid = Grid::new(2, 2, 1, 1.0, 1.0, 1.0).unwrap();

    let error = TetrahedralMesh::from_grid_vertices(&grid).unwrap_err();

    assert!(format!("{error}").contains("at least 2 vertices per axis"));
}

#[test]
fn fine_grid_preserves_volume_and_normalized_quality() {
    let spacing: f64 = 50.0e-6;
    let grid = Grid::new(2, 2, 2, spacing, spacing, spacing).unwrap();
    let mesh = TetrahedralMesh::from_grid_vertices(&grid).unwrap();

    assert_eq!(mesh.elements.len(), 6);
    assert!((mesh.statistics().total_volume / spacing.powi(3) - 1.0).abs() < 1e-12);
    let expected_quality = 2.0_f64.sqrt() / (5.0_f64 / 3.0).powf(1.5);
    for element in &mesh.elements {
        assert!((element.quality - expected_quality).abs() < 1e-12);
    }
}

#[test]
fn regular_tetrahedron_scores_one_and_coplanar_nodes_are_rejected() {
    for scale in [50.0e-6, 1.0, 1000.0] {
        let mut mesh = TetrahedralMesh::new();
        for point in [
            [scale, scale, scale],
            [scale, -scale, -scale],
            [-scale, scale, -scale],
            [-scale, -scale, scale],
            [scale / 2.0, scale / 2.0, 0.0],
        ] {
            mesh.add_node(point, MeshBoundaryType::Interior);
        }

        let element = mesh.add_element([0, 1, 2, 3], 0).unwrap();
        assert!((mesh.elements[element].quality - 1.0).abs() < 1e-12);
        assert!(mesh.add_element([0, 1, 2, 4], 0).is_err());
    }
}

/// Signed volume of the tetrahedron spanned by `face` and the mesh centroid;
/// positive when the face normal points away from the centroid.
fn outward_volume(mesh: &TetrahedralMesh, face: [usize; 3], centroid: [f64; 3]) -> f64 {
    let [a, b, c] = face.map(|n| mesh.nodes[n].coordinates);
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let d = [a[0] - centroid[0], a[1] - centroid[1], a[2] - centroid[2]];
    n[0] * d[0] + n[1] * d[1] + n[2] * d[2]
}

#[test]
fn oriented_boundary_faces_point_outward() {
    // Unit cube split into five tetrahedra. Sorted face keys left 6 of its 12
    // boundary triangles wound inward (#1421).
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

    let faces = mesh.oriented_boundary_faces();
    assert_eq!(faces.len(), 12);
    let sorted_inward = mesh
        .boundary_faces
        .keys()
        .filter(|&&face| outward_volume(&mesh, face, [0.5; 3]) < 0.0)
        .count();
    assert!(
        sorted_inward > 0,
        "fixture must exercise mis-wound sorted keys"
    );
    for face in faces {
        assert!(
            outward_volume(&mesh, face, [0.5; 3]) > 0.0,
            "boundary face {face:?} is wound inward"
        );
    }
}
