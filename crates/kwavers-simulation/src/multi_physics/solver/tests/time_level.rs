//! Time-level checks use an internal clock independent of transferred pressure.
use super::*;
use kwavers_core::error::{KwaversError, PhysicsError};

fn system(
    strategy: SimulationCouplingStrategy,
    budget: usize,
    coupled: bool,
) -> SimulationMultiPhysicsSolver {
    let mut solver = SimulationMultiPhysicsSolver::new(MultiPhysicsConfig {
        coupling_strategy: strategy,
        max_iterations: budget,
        tolerance: 1e-12,
        relaxation_factor: 1.0,
        ..Default::default()
    });
    let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
    let mut source = MockSolver::new(Acoustic, grid.clone());
    source.evolve = true;
    solver.add_solver(Box::new(source)).unwrap();
    if coupled {
        let mut target = MockSolver::new(Thermal, grid);
        target.passive = true;
        solver.add_solver(Box::new(target)).unwrap();
        solver.add_coupling(Acoustic, Thermal).unwrap();
    }
    solver
}

fn sample(
    solver: &SimulationMultiPhysicsSolver,
    domain: SimulationPhysicsDomain,
    field: &str,
) -> f64 {
    solver.solvers[&domain].get_field(field).unwrap()[[0, 0, 0]]
}

#[test]
fn independent_physics_advances_once_regardless_of_budget() {
    for strategy in [Explicit, Implicit, Monolithic, Partitioned] {
        let mut solver = system(strategy, 3, false);
        solver.step_coupled(1e-6).unwrap();
        assert_eq!(sample(&solver, Acoustic, "pressure"), 1e-6);
        assert_eq!(sample(&solver, Acoustic, "clock"), 1e-6);
    }
}

#[test]
fn strong_exchange_commits_one_clock_tick_after_three_trials() {
    for strategy in [Implicit, Monolithic] {
        let mut solver = system(strategy, 5, true);
        for t in [1e-6, 2e-6] {
            assert_eq!(solver.step_coupled(1e-6).unwrap(), 0.0);
            assert_eq!(solver.convergence_history(), &[1e-6, 1e-6, 0.0]);
            for d in [Acoustic, Thermal] {
                assert_eq!(sample(&solver, d, "clock"), t);
                assert_eq!(sample(&solver, d, "pressure"), t);
            }
        }
    }
}

#[test]
fn exhausted_trials_leave_both_clocks_and_fields_unchanged() {
    for strategy in [Implicit, Monolithic] {
        let mut solver = system(strategy, 2, true);
        for _ in 0..2 {
            assert!(matches!(
                solver.step_coupled(1e-6),
                Err(KwaversError::Physics(PhysicsError::ConvergenceFailure {
                    iterations: 2,
                    ..
                }))
            ));
            assert!(!solver.has_converged());
            for d in [Acoustic, Thermal] {
                assert_eq!(sample(&solver, d, "clock"), 0.0);
                assert_eq!(sample(&solver, d, "pressure"), 0.0);
            }
        }
    }
}

#[test]
fn invalid_intervals_and_empty_budgets_cannot_commit() {
    let mut solver = system(Implicit, 0, true);
    assert!(solver.step_coupled(1e-6).is_err());
    let mut independent = system(Explicit, 1, false);
    for dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(independent.step_coupled(dt).is_err());
        assert_eq!(sample(&independent, Acoustic, "clock"), 0.0);
    }
}

#[test]
fn failing_trial_cannot_leak_a_partial_step() {
    for strategy in [Implicit, Monolithic] {
        let mut solver = system(strategy, 5, false);
        let mut target = MockSolver::new(Thermal, solver.solvers[&Acoustic].grid().clone());
        target.fail_after_tick = true;
        solver.add_solver(Box::new(target)).unwrap();
        solver.add_coupling(Acoustic, Thermal).unwrap();
        assert!(solver.step_coupled(1e-6).is_err());
        for d in [Acoustic, Thermal] {
            assert_eq!(sample(&solver, d, "clock"), 0.0);
            assert_eq!(sample(&solver, d, "pressure"), 0.0);
        }
        assert!(solver.convergence_history().is_empty());
    }
}
