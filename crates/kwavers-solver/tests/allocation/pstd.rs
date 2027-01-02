use kwavers_boundary::cpml::CPMLConfig;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_solver::forward::pstd::config::{BoundaryConfig, KSpaceMethod, PSTDConfig};
use kwavers_solver::forward::pstd::PSTDSolver;
use kwavers_source::GridSource;
use leto::Array3;
use mnemosyne::counting::measure;

fn pstd_solver_with_initial_pressure(n: usize, kspace_method: KSpaceMethod) -> PSTDSolver {
    let grid = Grid::new(n, n, n, 1.0e-4, 1.0e-4, 1.0e-4).expect("valid grid");
    let medium = HomogeneousMedium::new(1_000.0, 1_500.0, 0.0, 0.0, &grid);
    let mut p0 = Array3::zeros((n, n, n));
    p0[[n / 2, n / 2, n / 2]] = 1.0;
    let source = GridSource {
        p0: Some(p0),
        ..GridSource::new_empty()
    };
    let config = PSTDConfig {
        dt: 0.3 * 1.0e-4 / 1_500.0,
        nt: 16,
        boundary: if kspace_method == KSpaceMethod::KSpaceSecondOrder {
            BoundaryConfig::None
        } else {
            BoundaryConfig::CPML(CPMLConfig::with_thickness(n / 4))
        },
        smooth_sources: false,
        kspace_method,
        ..PSTDConfig::default()
    };
    PSTDSolver::new(config, grid, &medium, source).expect("valid solver")
}

/// A long run is the step repeated, so any allocation a step makes is paid
/// once per step for the whole run. After the first steps have built their
/// plans and thread-local scratch, further steps on the calling thread
/// allocate nothing. The window is thread-scoped: allocations on moirai
/// workers are outside it.
#[test]
fn pstd_steps_after_setup_do_not_allocate() {
    for kspace_method in [
        KSpaceMethod::KSpaceFirstOrder,
        KSpaceMethod::KSpaceSecondOrder,
    ] {
        let mut solver = pstd_solver_with_initial_pressure(16, kspace_method);
        for _ in 0..4 {
            solver.step_forward().expect("setup step");
        }
        let before = solver.fields.p.clone();
        let ((), change) = measure(|| {
            for _ in 0..8 {
                solver.step_forward().expect("stable step");
            }
        });
        assert_eq!(change.allocations, 0, "{kspace_method:?}");
        assert_eq!(change.reallocations, 0, "{kspace_method:?}");
        assert_ne!(
            solver.fields.p.as_slice(),
            before.as_slice(),
            "the window must cover steps that advance the field"
        );
    }
}
