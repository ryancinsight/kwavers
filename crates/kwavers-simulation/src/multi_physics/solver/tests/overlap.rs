//! Partial-overlap transfers (#1797): a coupler edge changes the target only
//! where the source supplies data. Two 8-cell 1-D domains with h = 1 mm.

use super::super::super::{MultiPhysicsFieldCoupler, SchwarzCoupling};
use super::{Acoustic, CoupledPhysicsSolver, MockSolver, SimulationPhysicsDomain, Thermal};
use kwavers_grid::Grid;
use std::collections::HashMap;

fn domain(origin: f64, value: f64, physics: SimulationPhysicsDomain) -> MockSolver {
    let mut grid = Grid::new(8, 1, 1, 1e-3, 1e-3, 1e-3).unwrap();
    grid.origin[0] = origin;
    let mut solver = MockSolver::new(physics, grid);
    solver.field.fill(value);
    solver.passive = true;
    solver
}

fn values(solver: &MockSolver) -> Vec<f64> {
    solver.field.iter().copied().collect()
}

fn coupled(source: &MockSolver, target: &MockSolver) -> MultiPhysicsFieldCoupler {
    let mut coupler = MultiPhysicsFieldCoupler::new();
    coupler
        .add_coupling(source.domain, target.domain, &source.grid, &target.grid)
        .unwrap();
    coupler
}

fn transfer(coupler: &MultiPhysicsFieldCoupler, a: &MockSolver, b: &mut MockSolver, w: f64) {
    coupler
        .transfer_field(a.domain, b.domain, "pressure", a, b, w)
        .unwrap();
}

#[test]
fn disjoint_grids_leave_target_unchanged() {
    let a = domain(0.0, 3.0, Acoustic);
    let mut t = domain(20e-3, 7.0, Thermal);
    let coupler = coupled(&a, &t);
    transfer(&coupler, &a, &mut t, 1.0);
    assert_eq!(values(&t), [7.0; 8]);
}

#[test]
fn half_overlap_writes_only_the_intersection() {
    let a = domain(0.0, 3.0, Acoustic);
    let mut t = domain(4e-3, 7.0, Thermal);
    let coupler = coupled(&a, &t);
    transfer(&coupler, &a, &mut t, 1.0);
    assert_eq!(values(&t), [3.0, 3.0, 3.0, 3.0, 7.0, 7.0, 7.0, 7.0]);
}

/// Repeated under-relaxed exchanges converge to the source on the overlap and
/// do not decay the rest as (1 − ω)^n.
#[test]
fn repeated_relaxed_exchange_preserves_uncovered_cells() {
    let t = domain(4e-3, 7.0, Thermal);
    let mut a = domain(0.0, 3.0, Acoustic);
    let coupler = coupled(&t, &a);
    for _ in 0..10 {
        transfer(&coupler, &t, &mut a, 0.5);
    }
    let a = values(&a);
    assert_eq!(&a[..4], [3.0; 4]);
    let expected = 7.0 - 4.0 * 0.5_f64.powi(10);
    for v in &a[4..] {
        assert!((v - expected).abs() < 1e-12, "{v} vs {expected}");
    }
}

/// The source spans [−3.5, 4.5) mm, so target cell 4 = [4, 5) mm is half
/// covered and relaxes only its covered half:
/// 0.5·7 + 0.5·3 = 5 (the overwrite gave 3.5).
#[test]
fn half_covered_boundary_cell_blends_by_coverage() {
    let t = domain(-3.5e-3, 7.0, Thermal);
    let mut a = domain(0.0, 3.0, Acoustic);
    let coupler = coupled(&t, &a);
    transfer(&coupler, &t, &mut a, 1.0);
    // Non-nested faces: the remap weights carry O(ε) rounding.
    let expected = [7.0, 7.0, 7.0, 7.0, 5.0, 3.0, 3.0, 3.0];
    for (i, (v, e)) in values(&a).iter().zip(expected).enumerate() {
        assert!((v - e).abs() < 1e-12, "cell {i}: {v} vs {e}");
    }
}

/// Bidirectional Schwarz sweep on overlapping grids keeps each domain's own
/// state outside the overlap.
#[test]
fn bidirectional_schwarz_sweep_keeps_each_domain_outside_the_overlap() {
    let a = domain(0.0, 3.0, Acoustic);
    let t = domain(4e-3, 7.0, Thermal);
    let mut coupler = coupled(&a, &t);
    coupler
        .add_coupling(Thermal, Acoustic, &t.grid, &a.grid)
        .unwrap();
    let mut solvers: HashMap<_, Box<dyn CoupledPhysicsSolver>> = HashMap::new();
    solvers.insert(Acoustic, Box::new(a));
    solvers.insert(Thermal, Box::new(t));
    let mut schwarz = SchwarzCoupling::new(1.0, 10, 1e-9);
    schwarz
        .schwarz_step(&mut coupler, &mut solvers, 1e-6)
        .unwrap();
    let field = |d| -> Vec<f64> {
        solvers[&d]
            .get_field("pressure")
            .unwrap()
            .iter()
            .copied()
            .collect()
    };
    assert_eq!(field(Acoustic), [3.0; 8]);
    assert_eq!(field(Thermal), [3.0, 3.0, 3.0, 3.0, 7.0, 7.0, 7.0, 7.0]);
}
