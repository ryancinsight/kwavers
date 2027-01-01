//! A borrowed face stream needs no scratch mesh, only the returned normals.
use kwavers_solver::forward::bem::{compute_vertex_normals, geometry::triangle_area_normal};
use mnemosyne::counting::measure;
use tracing::info_span;

#[test]
fn only_the_vertex_result_allocates() {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let [a, b, c] = info_span!("arrange")
        .in_scope(|| std::hint::black_box([[0.; 3], [0., 2., 0.], [0., 0., -3.]]));
    let ((metric, normals), delta) = info_span!("act").in_scope(|| {
        measure(|| {
            (
                triangle_area_normal(a, b, c),
                compute_vertex_normals(&[a, b, c], &[[0, 1, 2]]),
            )
        })
    });
    let _assert = info_span!("assert", ?delta).entered();
    assert_eq!(metric, (3., [-1., 0., 0.]));
    assert_eq!(normals, [[-1., 0., 0.]; 3]);
    assert_eq!(delta.allocations, 1);
    assert_eq!(delta.reallocations, 0);
    assert_eq!(delta.deallocations, 0);
    assert_eq!(delta.bytes_allocated, size_of_val(normals.as_slice()));
}
