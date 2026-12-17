//! The catalog builds the FDTD plugin for the integrator's step (#1762).
//!
//! The FDTD solver gates its construction step by the CFL limit and refuses
//! any other step afterwards, so the plugin must be built with the `dt` the
//! manager will drive it with. Before the catalog passed `dt` through, it
//! built the plugin with `FdtdConfig::default().dt = 1e-7 s`, which on a
//! 0.1 mm grid in water is `ν = c·dt/dx ≈ 1.5`, far past the 3-D staggered
//! second-order limit `1/√3` (Taflove & Hagness 2005, §4.7), so a fine grid
//! failed to initialise at any integrator step.

use super::PhysicsCatalog;
use kwavers_core::constants::{DENSITY_WATER, SOUND_SPEED_WATER};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_physics::factory::config::PhysicsConfig;
use kwavers_physics::factory::models::{
    AcousticSolver, PhysicsBoundaryCondition, PhysicsModelConfig, PhysicsModelType,
};

#[test]
fn catalog_builds_fdtd_plugin_for_the_integrator_step() {
    let dx = 1.0e-4;
    let dt = 2.0e-8;
    let grid = Grid::new(8, 8, 8, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(DENSITY_WATER, SOUND_SPEED_WATER, 0.0, 0.0, &grid);
    assert!(
        SOUND_SPEED_WATER * dt / dx < 1.0 / 3.0_f64.sqrt(),
        "the integrator step must be stable on this grid"
    );
    assert!(
        SOUND_SPEED_WATER * 1.0e-7 / dx > 1.0,
        "the default FDTD step must be unstable on this grid"
    );

    let mut config = PhysicsConfig::new();
    config.models.clear();
    config.models.push(PhysicsModelConfig {
        model_type: PhysicsModelType::LinearAcoustics {
            solver_type: AcousticSolver::FDTD { order: 2 },
            boundary_conditions: PhysicsBoundaryCondition::Absorbing { pml_layers: 2 },
        },
        enabled: true,
        parameters: std::collections::HashMap::new(),
    });
    let mut manager = PhysicsCatalog::build(&config, &grid, &medium, dt).unwrap();
    manager
        .initialize_all(&grid, &medium)
        .unwrap_or_else(|e| panic!("FDTD plugin built for dt = {dt:e} s must initialise: {e}"));
}
