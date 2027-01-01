//! Public dispatch checks for the one-column frequency-domain record.
use crate::dispatch::test_support::request;
use crate::{HelmholtzConfig, NonlinearConfig, SimulationRunner};
use kwavers_core::error::KwaversError;
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_solver::config::SolverType;
use leto::Array3;
use tracing::info_span;

use aequitas::systems::si::quantities::{Frequency, Velocity};
use aequitas::systems::si::units::{Hertz, MeterPerSecond};
use kwavers_transducer::array_2d::{TransducerArray2D, TransducerArray2DConfig};
fn transducer() -> TransducerArray2D {
    TransducerArray2D::new(
        TransducerArray2DConfig::default(),
        Velocity::from_unit::<MeterPerSecond>(1500.),
        Frequency::from_unit::<Hertz>(50000.),
    )
    .unwrap()
}

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn reject_mismatched_volume_shapes() {
    let _guard = trace();
    for solver in [SolverType::BEM, SolverType::Helmholtz] {
        for source in [false, true] {
            let _case = info_span!("case", ?solver, source).entered();
            let grid = info_span!("arrange")
                .in_scope(|| Grid::new(4, 3, 3, 0.001, 0.001, 0.001).expect("grid"));
            let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
            let nonlinear = NonlinearConfig::default();
            let frequency = HelmholtzConfig::default().with_frequency(10000.0);
            let mut req = request(&grid, &medium, &nonlinear);
            req.solver_type = solver;
            req.helmholtz = Some(&frequency);
            // Same element count but the axes differ.
            if source {
                req.grid_source.p0 = Some(Array3::from_elem([3, 4, 3], 1.0));
            } else {
                req.sensor_mask = Some(Array3::from_elem([3, 4, 3], false));
            }
            let result = info_span!("act").in_scope(|| SimulationRunner::run(&req, Vec::new()));
            let _span = info_span!("assert").entered();
            let field = if source { "p0" } else { "sensor_mask" };
            assert!(
                matches!(&result,Err(KwaversError::InvalidInput(msg)) if msg.contains(field) && msg.contains("shape")),
                "{field}: {result:?}"
            );
        }
    }
}

#[test]
fn empty_frequency_selection_has_no_rows() {
    let _guard = trace();
    let grid = info_span!("arrange").in_scope(|| Grid::new(4, 3, 3, 0.001, 0.001, 0.001).unwrap());
    let transducers = [transducer()];
    let medium = HomogeneousMedium::from_minimal(1000., 1500., &grid);
    let nonlinear = NonlinearConfig::default();
    let frequency = HelmholtzConfig::default().with_frequency(50000.);
    let mut req = request(&grid, &medium, &nonlinear);
    req.transducers_for_rs = &transducers;
    req.helmholtz = Some(&frequency);
    for solver in [
        SolverType::BEM,
        SolverType::Helmholtz,
        SolverType::RayleighSommerfeld,
    ] {
        req.solver_type = solver;
        req.sensor_mask = Some(Array3::from_elem([3, 4, 3], true));
        let invalid =
            info_span!("act", ?solver).in_scope(|| SimulationRunner::run(&req, Vec::new()));
        info_span!("assert").in_scope(||assert!(matches!(invalid,Err(KwaversError::InvalidInput(msg)) if msg.contains("sensor_mask") && msg.contains("shape"))));
        for mask in [None, Some(Array3::from_elem([4, 3, 3], false))] {
            req.sensor_mask = mask;
            let result = info_span!("act", ?solver)
                .in_scope(|| SimulationRunner::run(&req, Vec::new()))
                .unwrap();
            let _assert = info_span!("assert").entered();
            assert_eq!(result.sensor_data.shape(), [0, 1]);
            assert!(result.stats.is_none());
        }
    }
}

#[test]
fn bem_matches_full_volume_classification() {
    use kwavers_math::fft::Complex64;
    use kwavers_mesh::tetrahedral::TetrahedralMesh;
    use kwavers_solver::forward::bem::{BemConfig, BemSolver};
    let _guard = trace();
    let mut grid =
        info_span!("arrange").in_scope(|| Grid::new(4, 3, 3, 0.0012, 0.0015, 0.002).unwrap());
    grid.origin = [-0.0036, 0.002, 0.001];
    let medium = HomogeneousMedium::from_minimal(1000., 1500., &grid);
    let nonlinear = NonlinearConfig::default();
    let frequency = HelmholtzConfig::default().with_frequency(50000.);
    let mut req = request(&grid, &medium, &nonlinear);
    req.solver_type = SolverType::BEM;
    req.helmholtz = Some(&frequency);
    let mut sparse = Array3::zeros([4, 3, 3]);
    sparse[[0, 0, 0]] = 1.;
    sparse[[3, 2, 2]] = -2.;
    sparse[[1, 1, 1]] = 17.; // interior load must be ignored
    let mesh = TetrahedralMesh::from_grid_vertices(&grid).unwrap();
    // The translated last vertex distinguishes a fused coordinate from
    // separately rounded multiplication and addition (which give zero).
    assert_ne!(mesh.nodes[3].coordinates[0], 3.0 * grid.dx + grid.origin[0]);
    let wavenumber = std::f64::consts::TAU * 50000. / 1500.;
    for p0 in [
        Some(sparse),
        Some(Array3::from_elem([4, 3, 3], 2.)),
        Some(Array3::zeros([4, 3, 3])),
        None,
    ] {
        req.grid_source.p0 = p0;
        let mut solver = BemSolver::from_mesh(
            BemConfig {
                wavenumber,
                frequency: 50000.,
                sound_speed: 1500.,
                tolerance: 5e-4,
                ..Default::default()
            },
            &mesh,
        )
        .unwrap();
        let mut radiation = Vec::new();
        for global in 0..36 {
            if let Some(local) = solver.local_index(global) {
                let index = [global % 4, global / 4 % 3, global / 12];
                let value = req.grid_source.p0.as_ref().map_or(0., |a| a[index]);
                if value == 0. {
                    radiation.push(local);
                } else {
                    solver
                        .boundary_manager()
                        .add_dirichlet(vec![(local, Complex64::new(value, 0.))]);
                }
            }
        }
        if !radiation.is_empty() {
            solver.boundary_manager().add_radiation(radiation);
        }
        let solution = solver.solve(wavenumber, None).unwrap();
        for dense in [false, true] {
            let mut mask = Array3::from_elem([4, 3, 3], dense);
            mask[[1, 1, 1]] = true;
            mask[[2, 1, 1]] = true;
            let mut points = Vec::new();
            for i in 0..4 {
                for j in 0..3 {
                    for k in 0..3 {
                        if mask[[i, j, k]] {
                            points.push(mesh.nodes[i + 4 * j + 12 * k].coordinates);
                        }
                    }
                }
            }
            let points = leto::Array1::from_vec(points.len(), points).unwrap();
            let expected = solver.compute_scattered_field(&points, &solution).unwrap();
            if req
                .grid_source
                .p0
                .as_ref()
                .is_some_and(|p| p[[0, 0, 0]] != 0.)
            {
                assert!(expected.iter().any(|v| v.norm() > 0.));
            }
            req.sensor_mask = Some(mask);
            let result = info_span!("act", dense)
                .in_scope(|| SimulationRunner::run(&req, Vec::new()))
                .unwrap();
            let _assert = info_span!("assert").entered();
            assert_eq!(result.sensor_data.shape(), [expected.len(), 1]);
            let stats = result.stats.unwrap();
            for (row, v) in expected.iter().enumerate() {
                let magnitude = v.norm();
                assert!(magnitude.is_finite());
                for got in [
                    result.sensor_data[[row, 0]],
                    stats.p_min[row],
                    stats.p_max[row],
                    stats.p_final[row],
                    stats.p_rms[row],
                ] {
                    assert_eq!(got.to_bits(), magnitude.to_bits());
                }
            }
        }
    }
}

#[test]
fn multi_plane_records_match_individual_sensors() {
    let _guard = trace();
    let grid = info_span!("arrange").in_scope(|| Grid::new(8, 8, 8, 0.001, 0.001, 0.001).unwrap());
    let transducers = [transducer()];

    let medium = HomogeneousMedium::from_minimal(1000., 1500., &grid);
    let nonlinear = NonlinearConfig::default();
    let frequency = HelmholtzConfig::default().with_frequency(50000.);
    let mut req = request(&grid, &medium, &nonlinear);
    req.transducers_for_rs = &transducers;
    req.helmholtz = Some(&frequency);
    let indices = [[1, 2, 3], [2, 4, 5], [4, 3, 3]];
    for solver in [SolverType::RayleighSommerfeld, SolverType::Helmholtz] {
        req.solver_type = solver;
        if matches!(solver, SolverType::Helmholtz) {
            let mut load = Array3::zeros([8, 8, 8]);
            load[[1, 2, 3]] = 1.;
            req.grid_source.p0 = Some(load);
        }
        let mut sample = |selected: &[[usize; 3]]| {
            let mut mask = Array3::from_elem([8, 8, 8], false);
            for &index in selected {
                mask[index] = true;
            }
            req.sensor_mask = Some(mask);
            info_span!("act", ?solver, ?selected)
                .in_scope(|| SimulationRunner::run(&req, Vec::new()))
                .unwrap()
        };
        let expected = indices.map(|index| sample(&[index]).sensor_data[[0, 0]]);
        let result = sample(&indices);
        let _assert = info_span!("assert").entered();
        assert_eq!(result.sensor_data.shape(), [3, 1]);
        assert!(expected.iter().all(|v| v.is_finite() && *v > 0.));
        assert_ne!(expected[0].to_bits(), expected[1].to_bits());
        let stats = result.stats.unwrap();
        for (row, value) in expected.into_iter().enumerate() {
            for got in [
                result.sensor_data[[row, 0]],
                stats.p_min[row],
                stats.p_max[row],
                stats.p_rms[row],
                stats.p_final[row],
            ] {
                assert_eq!(got.to_bits(), value.to_bits());
            }
        }
    }
}
