//! Tests for multi-physics solver.

use super::super::{
    CoupledPhysicsSolver, MultiPhysicsConfig, SimulationCouplingStrategy, SimulationPhysicsDomain,
};
use super::core::SimulationMultiPhysicsSolver;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::{Array3, ArrayView3};

#[derive(Clone)]
struct MockSolver {
    domain: SimulationPhysicsDomain,
    grid: Grid,
    field: Array3<f64>,
    passive: bool,
    clock: Array3<f64>,
    evolve: bool,
    reject_write: bool,
    fail_after_tick: bool,
}

impl MockSolver {
    fn new(domain: SimulationPhysicsDomain, grid: Grid) -> Self {
        let field = Array3::zeros((grid.nx, grid.ny, grid.nz));
        Self {
            domain,
            grid,
            field,
            passive: false,
            clock: Array3::zeros((1, 1, 1)),
            evolve: false,
            reject_write: false,
            fail_after_tick: false,
        }
    }
}

impl CoupledPhysicsSolver for MockSolver {
    fn domain_type(&self) -> SimulationPhysicsDomain {
        self.domain
    }

    fn grid(&self) -> &Grid {
        &self.grid
    }

    fn get_field(&self, field_name: &str) -> KwaversResult<ArrayView3<'_, f64>> {
        if field_name == "clock" {
            return Ok(self.clock.view());
        }
        Ok(self.field.view())
    }

    fn set_field(&mut self, _field_name: &str, field: ArrayView3<f64>) -> KwaversResult<()> {
        if self.reject_write {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "write rejected".into(),
            ));
        }
        self.field.assign(&field);
        Ok(())
    }

    fn fork_for_trial(&self) -> KwaversResult<Box<dyn CoupledPhysicsSolver>> {
        Ok(Box::new(self.clone()))
    }

    fn step(&mut self, dt: f64) -> KwaversResult<()> {
        self.clock[[0, 0, 0]] += dt;
        if self.fail_after_tick {
            return Err(kwavers_core::error::KwaversError::InvalidInput(
                "failure after clock advance".into(),
            ));
        }
        if self.evolve {
            for v in self.field.iter_mut() {
                *v += dt;
            }
            return Ok(());
        }
        if !self.passive {
            self.field.fill(1.0);
        }
        Ok(())
    }

    fn get_coupling_source(
        &self,
        _target_domain: SimulationPhysicsDomain,
    ) -> KwaversResult<Option<Array3<f64>>> {
        Ok(Some(self.field.clone()))
    }

    fn apply_coupling_source(
        &mut self,
        _source_domain: SimulationPhysicsDomain,
        source: ArrayView3<f64>,
    ) -> KwaversResult<()> {
        for (f, s) in self.field.iter_mut().zip(source.iter()) {
            *f += *s;
        }
        Ok(())
    }
}

#[test]
fn test_multi_physics_solver_creation() {
    let config = MultiPhysicsConfig::default();
    let solver = SimulationMultiPhysicsSolver::new(config);

    assert_eq!(solver.solvers.len(), 0);
    assert_eq!(solver.convergence_history.len(), 0);
}

#[test]
fn test_add_solver() {
    let mut solver = SimulationMultiPhysicsSolver::new(MultiPhysicsConfig::default());
    let grid = Grid::new(10, 10, 10, 0.001, 0.001, 0.001).unwrap();
    let mock_solver = Box::new(MockSolver::new(SimulationPhysicsDomain::Acoustic, grid));

    solver.add_solver(mock_solver).unwrap();
    assert_eq!(solver.solvers.len(), 1);
}

#[test]
fn test_explicit_coupling() {
    let mut solver = SimulationMultiPhysicsSolver::new(MultiPhysicsConfig {
        coupling_strategy: SimulationCouplingStrategy::Explicit,
        ..Default::default()
    });

    let grid = Grid::new(8, 8, 8, 0.001, 0.001, 0.001).unwrap();
    let acoustic_solver = Box::new(MockSolver::new(
        SimulationPhysicsDomain::Acoustic,
        grid.clone(),
    ));

    solver.add_solver(acoustic_solver).unwrap();

    let residual = solver.step_coupled(1e-6).unwrap();
    assert_eq!(residual, 1.0);
    assert_eq!(solver.convergence_history(), &[1.0]);
}

/// Monolithic coupling with a single physics domain is equivalent to uncoupled:
/// no inter-domain transfers occur, and the solver steps exactly once.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_monolithic_coupling_single_domain() {
    let mut solver = SimulationMultiPhysicsSolver::new(MultiPhysicsConfig {
        coupling_strategy: SimulationCouplingStrategy::Monolithic,
        max_iterations: 10,
        tolerance: 1e-8,
        ..Default::default()
    });

    let grid = Grid::new(4, 4, 4, 0.001, 0.001, 0.001).unwrap();
    let acoustic_solver = Box::new(MockSolver::new(SimulationPhysicsDomain::Acoustic, grid));
    solver.add_solver(acoustic_solver).unwrap();

    let residual = solver.step_coupled(1e-6).unwrap();
    assert_eq!(residual, 0.0);
    assert_eq!(solver.convergence_history(), &[0.0]);
    assert_eq!(
        solver.solvers[&SimulationPhysicsDomain::Acoustic]
            .get_field("pressure")
            .unwrap()[[0, 0, 0]],
        1.0
    );
}

/// Monolithic coupling with two identical domains reaches the exact fixed point
/// after one corrective iteration.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_monolithic_coupling_two_domains_reaches_fixed_point() {
    let mut solver = SimulationMultiPhysicsSolver::new(MultiPhysicsConfig {
        coupling_strategy: SimulationCouplingStrategy::Monolithic,
        max_iterations: 5,
        tolerance: 1e-8,
        relaxation_factor: 0.5,
        adaptive_timestep: false,
        min_dt: 1e-9,
        max_dt: 1e-3,
    });

    let grid = Grid::new(4, 4, 4, 0.001, 0.001, 0.001).unwrap();
    let acoustic = Box::new(MockSolver::new(
        SimulationPhysicsDomain::Acoustic,
        grid.clone(),
    ));
    let thermal = Box::new(MockSolver::new(
        SimulationPhysicsDomain::Thermal,
        grid.clone(),
    ));
    solver.add_solver(acoustic).unwrap();
    solver.add_solver(thermal).unwrap();
    solver
        .add_coupling(
            SimulationPhysicsDomain::Acoustic,
            SimulationPhysicsDomain::Thermal,
        )
        .unwrap();
    solver
        .add_coupling(
            SimulationPhysicsDomain::Thermal,
            SimulationPhysicsDomain::Acoustic,
        )
        .unwrap();

    let residual = solver.step_coupled(1e-6).unwrap();
    assert_eq!(residual, 0.0);
    assert_eq!(solver.convergence_history(), &[1.0, 0.0]);
}

use super::super::{MultiPhysicsFieldCoupler, SchwarzCoupling};
use SimulationCouplingStrategy::{Explicit, Implicit, Monolithic, Partitioned};
use SimulationPhysicsDomain::{Acoustic, Thermal};

fn directed(strategy: SimulationCouplingStrategy, reject: bool) -> SimulationMultiPhysicsSolver {
    let mut solver = SimulationMultiPhysicsSolver::new(MultiPhysicsConfig {
        coupling_strategy: strategy,
        relaxation_factor: 0.5,
        max_iterations: 2,
        ..Default::default()
    });
    let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
    for domain in [Thermal, Acoustic] {
        let mut mock = MockSolver::new(domain, grid.clone());
        mock.passive = true;
        mock.reject_write = reject && domain == Thermal;
        if domain == Acoustic {
            mock.field.fill(4.0);
        }
        solver.add_solver(Box::new(mock)).unwrap();
    }
    solver.add_coupling(Acoustic, Thermal).unwrap();
    solver
}

#[test]
fn only_registered_direction_is_applied() {
    for strategy in [Explicit, Implicit, Monolithic, Partitioned] {
        let mut solver = directed(strategy, false);
        let residual = solver.step_coupled(1e-6).unwrap();
        assert_eq!(solver.convergence_history()[0], 2.0);
        assert_eq!(
            residual,
            if matches!(strategy, Implicit | Monolithic) {
                0.0
            } else {
                2.0
            }
        );
        assert_eq!(
            solver.solvers[&Acoustic].get_field("pressure").unwrap()[[0, 0, 0]],
            4.0
        );
        assert_eq!(
            solver.solvers[&Thermal].get_field("pressure").unwrap()[[0, 0, 0]],
            2.0
        );
    }
}

#[test]
fn rejected_write_aborts_jacobi() {
    for strategy in [Explicit, Implicit, Monolithic] {
        let mut solver = directed(strategy, true);
        assert!(solver.step_coupled(1e-6).is_err());
        assert!(solver.convergence_history().is_empty());
        assert_eq!(solver.solvers.len(), 2);
    }
}

#[test]
fn rejected_write_preserves_partitioned_solvers() {
    let mut solver = directed(Partitioned, true);
    for _ in 0..2 {
        assert!(solver.step_coupled(1e-6).is_err());
        assert_eq!(solver.solvers.len(), 2);
    }
}

#[test]
fn rejected_write_preserves_schwarz_solvers() {
    let mut solver = directed(Partitioned, true);
    let grid = solver.solvers[&Acoustic].grid();
    let mut coupler = MultiPhysicsFieldCoupler::new();
    coupler.add_coupling(Acoustic, Thermal, grid, grid).unwrap();
    let mut schwarz = SchwarzCoupling::new(0.5, 10, 1e-6);
    assert!(schwarz
        .schwarz_step(&mut coupler, &mut solver.solvers, 1e-6)
        .is_err());
    assert_eq!(solver.solvers.len(), 2);
}

#[test]
fn nonfinite_transfer_leaves_target_unchanged() {
    let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0).unwrap();
    let mut coupler = MultiPhysicsFieldCoupler::new();
    coupler
        .add_coupling(Acoustic, Thermal, &grid, &grid)
        .unwrap();
    let mut src = MockSolver::new(Acoustic, grid.clone());
    let mut tgt = MockSolver::new(Thermal, grid);
    src.field[[0, 0, 0]] = f64::NAN;
    assert!(coupler
        .transfer_field(Acoustic, Thermal, "pressure", &src, &mut tgt, 0.5)
        .is_err());
    assert_eq!(tgt.field[[0, 0, 0]], 0.0);
}

#[test]
fn translated_snapshot_and_live_transfer_agree() {
    let mut fine = Grid::new(4, 2, 2, 0.001, 0.002, 0.002).unwrap();
    fine.origin = [-0.25, 0.5, 0.125];
    let mut coarse = Grid::new(2, 2, 2, 0.002, 0.002, 0.002).unwrap();
    coarse.origin = fine.origin;
    let mut source = MockSolver::new(Acoustic, fine.clone());
    source.field[[1, 1, 0]] = 6.0;
    let mut target = MockSolver::new(Thermal, coarse.clone());
    let mut coupler = MultiPhysicsFieldCoupler::new();
    assert!(coupler
        .transfer_field_array(
            Acoustic,
            Thermal,
            "pressure",
            source.field.view(),
            &mut target,
            1.0
        )
        .is_err());
    coupler
        .add_coupling(Acoustic, Thermal, &fine, &coarse)
        .unwrap();
    assert_eq!(coupler.source_coverage(Acoustic, Thermal), Some(1.0));
    coupler
        .transfer_field(Acoustic, Thermal, "pressure", &source, &mut target, 1.0)
        .unwrap();
    assert_eq!(target.field[[0, 1, 0]], 3.0);
    target.field.fill(0.0);
    coupler
        .transfer_field_array(
            Acoustic,
            Thermal,
            "pressure",
            source.field.view(),
            &mut target,
            1.0,
        )
        .unwrap();
    assert_eq!(target.field[[0, 1, 0]], 3.0);
    for omega in [0.0, -1.0, 1.1, f64::NAN] {
        assert!(coupler
            .transfer_field(Acoustic, Thermal, "pressure", &source, &mut target, omega)
            .is_err());
    }
    target.grid.origin[1] += 0.001;
    assert!(coupler
        .transfer_field(Acoustic, Thermal, "pressure", &source, &mut target, 1.0)
        .is_err());
    assert_eq!(target.field[[0, 1, 0]], 3.0);
}

#[test]
fn schwarz_updates_only_the_registered_target() {
    let mut solver = directed(Partitioned, false);
    let grid = solver.solvers[&Acoustic].grid();
    let mut coupler = MultiPhysicsFieldCoupler::new();
    coupler.add_coupling(Acoustic, Thermal, grid, grid).unwrap();
    let mut schwarz = SchwarzCoupling::new(0.5, 10, 1e-6);
    let residual = schwarz
        .schwarz_step(&mut coupler, &mut solver.solvers, 1e-6)
        .unwrap();
    assert_eq!(residual, 2.0);
    assert_eq!(
        solver.solvers[&Acoustic].get_field("pressure").unwrap()[[0, 0, 0]],
        4.0
    );
    assert_eq!(
        solver.solvers[&Thermal].get_field("pressure").unwrap()[[0, 0, 0]],
        2.0
    );
}

mod overlap;
mod time_level;
