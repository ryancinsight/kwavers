//! Dyadic right triangles give exact areas independently of any vector kernel.
use kwavers_solver::forward::bem::geometry::triangle_area_normal;
use tracing::info_span;
use tracing_subscriber::fmt::format::FmtSpan;

#[test]
fn area_scales_quadratically_and_winding_controls_the_normal() {
    let subscriber = tracing_subscriber::fmt()
        .with_span_events(FmtSpan::FULL)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        // Squaring 2^(2e) leaves binary64 range at both extremes.
        for exponent in [0, -300, 300] {
            for sign in [-1.0, 1.0] {
                let _case = info_span!("right_triangle", exponent, sign).entered();
                let (a, b, c, area) = info_span!("arrange").in_scope(|| {
                    let h = 2.0_f64.powi(exponent);
                    (
                        [h, -h, h],
                        [h, 0.0, h],
                        [h, -h, h + sign * h],
                        2.0_f64.powi(2 * exponent - 1),
                    )
                });
                let measured = info_span!("act").in_scope(|| triangle_area_normal(a, b, c));
                info_span!("assert").in_scope(|| {
                    assert_eq!(measured, (area, [sign, 0.0, 0.0]));
                    assert_eq!(triangle_area_normal(a, c, b), (area, [-sign, 0.0, 0.0]));
                    assert_eq!(triangle_area_normal(a, b, a), (0.0, [0.0, 0.0, 1.0]));
                });
            }
        }
    });
}

#[test]
fn interface_axis_tips_keep_outward_area_weighted_normals() {
    use kwavers_mesh::tetrahedral::{MeshBoundaryType, TetrahedralMesh};
    use kwavers_solver::forward::hybrid::BemFemInterface;
    let subscriber = tracing_subscriber::fmt()
        .with_span_events(FmtSpan::FULL)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        for exponent in [0, -300, 300] {
            let _case = info_span!("tetrahedron", exponent).entered();
            let (mesh, ids) = info_span!("arrange").in_scope(|| {
                let h = 2.0_f64.powi(exponent);
                let mut mesh = TetrahedralMesh::new();
                let ids = [
                    [0.0; 3],
                    [h, 0.0, 0.0],
                    [0.0, 2.0 * h, 0.0],
                    [0.0, 0.0, 4.0 * h],
                ]
                .map(|p| mesh.add_node(p, MeshBoundaryType::Interior));
                mesh.add_element(ids, 0).unwrap();
                (mesh, ids)
            });
            let interface =
                info_span!("act").in_scope(|| BemFemInterface::new(&mesh, &ids).unwrap());
            info_span!("assert").in_scope(|| {
                // The closed surface sums to zero. At each axis tip only the opposite
                // coordinate plane is missing, so the sum points along that axis.
                assert_eq!(interface.fem_interface_nodes, ids);
                assert_eq!(
                    &interface.interface_normals[1..],
                    &[(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
                );
            });
        }
    });
}

#[test]
fn vertex_normals_weight_unequal_faces_and_leave_isolated_points_zero() {
    use kwavers_solver::forward::bem::compute_vertex_normals;
    let subscriber = tracing_subscriber::fmt()
        .with_span_events(FmtSpan::FULL)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        for exponent in [0, 300, -300] {
            let _case = info_span!("incident_faces", exponent).entered();
            let vertices = info_span!("arrange").in_scope(|| {
                let h = 2.0_f64.powi(exponent);
                [
                    [0.; 3],
                    [3. * h, 0., 0.],
                    [0., h, 0.],
                    [0., 0., 4. * h],
                    [h; 3],
                ]
            });
            let normals = info_span!("act")
                .in_scope(|| compute_vertex_normals(&vertices, &[[0, 1, 2], [0, 2, 3]]));
            info_span!("assert").in_scope(|| {
                // Areas are in ratio 3:4, so the weighted unit direction has denominator 5.
                assert_eq!(
                    normals,
                    [
                        [0.8, 0., 0.6],
                        [0., 0., 1.],
                        [0.8, 0., 0.6],
                        [1., 0., 0.],
                        [0.; 3]
                    ]
                );
            });
        }
    });
}

#[test]
fn relative_altitude_at_adjacent_values() {
    let subscriber = tracing_subscriber::fmt()
        .with_span_events(FmtSpan::FULL)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        // The longest edge is exactly one. Twice the area is the altitude.
        let limit = 4.0 * f64::EPSILON;
        for h in [limit.next_down(), limit, limit.next_up()] {
            let c = info_span!("arrange", h).in_scope(|| [0.5, 0.0, h]);
            let actual =
                info_span!("act", h).in_scope(|| triangle_area_normal([0.; 3], [1., 0., 0.], c));
            info_span!("assert", h).in_scope(|| {
                if h > limit {
                    assert_eq!(actual, (h / 2., [0., -1., 0.]));
                } else {
                    assert_eq!(actual, (0., [0., 0., 1.]));
                }
            });
        }
    });
}

#[test]
fn finite_incident_components_need_no_representable_total_length() {
    use kwavers_solver::forward::bem::compute_vertex_normals;
    let subscriber = tracing_subscriber::fmt()
        .with_span_events(FmtSpan::FULL)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let vertices = info_span!("arrange").in_scope(|| {
            let h = 2.0_f64.powi(511);
            let t = h * 0.5;
            // Ring u, u+v, v, -u, -u-v, -v. Every face has cross u × v.
            [
                [0.; 3],
                [0., h, 0.],
                [-t, h, t],
                [-t, 0., t],
                [0., -h, 0.],
                [t, -h, -t],
                [t, 0., -t],
            ]
        });
        // Each component 3 * 2^1022 fits, but 3 * sqrt(2) > 4.
        let normals = info_span!("act").in_scope(|| {
            compute_vertex_normals(
                &vertices,
                &[
                    [0, 1, 2],
                    [0, 2, 3],
                    [0, 3, 4],
                    [0, 4, 5],
                    [0, 5, 6],
                    [0, 6, 1],
                ],
            )
        });
        info_span!("assert").in_scope(|| {
            let s = 1.0 / 2.0_f64.sqrt();
            assert_eq!(normals, [[s, 0., s]; 7]);
        });
    });
}
