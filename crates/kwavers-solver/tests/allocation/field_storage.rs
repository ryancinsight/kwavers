//! Allocation and ordering contract at the public scattered-field boundary.
use kwavers_grid::Grid;
use kwavers_math::fft::Complex64;
use kwavers_mesh::tetrahedral::TetrahedralMesh;
use kwavers_solver::forward::bem::{BemConfig, BemSolver};
use leto::Array1;
use mnemosyne::counting::measure;
use moirai_parallel::ADAPTIVE_PARALLEL_THRESHOLD;
use tracing::info_span;

#[test]
fn field_owns_one_result_buffer() {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (solver, solution) = info_span!("arrange").in_scope(|| {
        let grid = Grid::new(3, 3, 3, 0.001, 0.0015, 0.002).unwrap();
        let mesh = TetrahedralMesh::from_grid_vertices(&grid).unwrap();
        let frequency = 50000.;
        let wavenumber = std::f64::consts::TAU * frequency / 1500.;
        let config = BemConfig {
            frequency,
            wavenumber,
            sound_speed: 1500.,
            tolerance: 5e-4,
            ..Default::default()
        };
        let mut solver = BemSolver::from_mesh(config, &mesh).unwrap();
        let n = solver.vertices.len();
        solver
            .boundary_manager()
            .add_dirichlet(vec![(0, Complex64::new(1., -0.5))]);
        solver.boundary_manager().add_radiation((1..n).collect());
        let solution = solver.solve(wavenumber, None).unwrap();
        (solver, solution)
    });
    let a = [0.04, 0.02, -0.03];
    let b = [-0.02, 0.05, 0.01];
    let individual = [a, b].map(|p| {
        let points = Array1::from_vec(1, vec![p]).unwrap();
        solver.compute_scattered_field(&points, &solution).unwrap()[0]
    });
    assert!(individual.iter().all(|z| z.is_finite() && z.norm() > 0.));
    assert_ne!(individual[0], individual[1]);
    tracing::info!(bits=?individual.map(|z| [z.re.to_bits(),z.im.to_bits()]),"singleton fields");
    // Cross the Moirai scheduling boundary. Worker scratch allocations
    // are outside the thread-local contract, but ordering is invariant.
    let parallel: Vec<_> = (0..=ADAPTIVE_PARALLEL_THRESHOLD).map(|i| i % 2).collect();
    for order in [&[][..], &[1], &[0, 1, 0], &parallel] {
        let n = order.len();
        let points = Array1::from_vec(n, order.iter().map(|&i| [a, b][i]).collect()).unwrap();
        let (field, delta) = info_span!("act", n)
            .in_scope(|| measure(|| solver.compute_scattered_field(&points, &solution).unwrap()));
        let _assert = info_span!("assert", n, ?delta).entered();
        assert_eq!(field.shape(), [n]);
        for (value, &i) in field.iter().zip(order) {
            assert_eq!(value.re.to_bits(), individual[i].re.to_bits());
            assert_eq!(value.im.to_bits(), individual[i].im.to_bits());
        }
        if n >= ADAPTIVE_PARALLEL_THRESHOLD {
            continue;
        }
        // One temporary triangle table for this mesh. Sequential far-field
        // integration needs no per-point scratch. Only the result survives.
        assert_eq!(delta.allocations, 1 + usize::from(n != 0), "{delta:?}");
        assert_eq!(delta.deallocations, 1);
        assert_eq!(delta.reallocations, 0);
        assert_eq!(
            delta.bytes_allocated - delta.bytes_deallocated,
            n * size_of::<Complex64>()
        );
    }
}
