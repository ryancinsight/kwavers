//! Multi-Physics Simulation Orchestration
//!
//! This module provides the orchestration framework for coupled multi-physics simulations,
//! enabling conservative field transfer between different physics domains (acoustic, thermal,
//! optical, chemical) with proper coupling strategies.
//!
//! ## Time integration
//!
//! Register each direction of exchange separately. Explicit and partitioned
//! steps update live solvers. For an implicit or monolithic pressure exchange,
//! every solver must implement [`CoupledPhysicsSolver::fork_for_trial`].
//! A single call advances one physical interval. Iterations use independent
//! trial states initialized at the beginning of that interval. A system with
//! no registered edges steps directly and needs no trial state.
//!
//! ```
//! use kwavers_simulation::{
//!     CoupledPhysicsSolver, MultiPhysicsConfig, SimulationCouplingStrategy,
//!     SimulationMultiPhysicsSolver, SimulationPhysicsDomain,
//! };
//! use kwavers_core::error::KwaversResult;
//!
//! fn advance(acoustic: Box<dyn CoupledPhysicsSolver>,
//!            thermal: Box<dyn CoupledPhysicsSolver>) -> KwaversResult<f64> {
//!     let mut solver = SimulationMultiPhysicsSolver::new(MultiPhysicsConfig {
//!         coupling_strategy: SimulationCouplingStrategy::Implicit,
//!         ..Default::default()
//!     });
//!     solver.add_solver(acoustic)?;
//!     solver.add_solver(thermal)?;
//!     solver.add_coupling(SimulationPhysicsDomain::Acoustic, SimulationPhysicsDomain::Thermal)?;
//!     solver.step_coupled(1e-6)
//! }
//! ```

pub mod conservation;
pub mod coupler;
pub mod interface;
mod residual;
pub mod residual_gas;
pub mod schwarz;
pub mod solver;

pub use conservation::MultiPhysicsConservationEnforcer;
pub use coupler::MultiPhysicsFieldCoupler;
pub use interface::SimulationMultiPhysicsInterface;
pub use residual_gas::ResidualGasField;
pub use schwarz::SchwarzCoupling;
pub use solver::SimulationMultiPhysicsSolver;

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::{Array3, ArrayView3};

/// Physics domain types for coupling
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimulationPhysicsDomain {
    /// Acoustic wave propagation
    Acoustic,
    /// Thermal diffusion/convection
    Thermal,
    /// Optical light transport
    Optical,
    /// Chemical reaction-diffusion
    Chemical,
    /// Elastic wave propagation
    Elastic,
    /// Electromagnetic fields
    Electromagnetic,
}

/// Coupling strategy for multi-physics simulations
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimulationCouplingStrategy {
    /// Explicit coupling (no iteration, use previous timestep values)
    Explicit,
    /// Implicit coupling (iterative solution until convergence)
    Implicit,
    /// Partitioned coupling (solve each physics sequentially with updates)
    Partitioned,
    /// Simultaneous exchange by fixed-point iteration of isolated trials
    Monolithic,
}

/// Configuration for multi-physics coupling
#[derive(Debug, Clone)]
pub struct MultiPhysicsConfig {
    /// Coupling strategy to use
    pub coupling_strategy: SimulationCouplingStrategy,
    /// Maximum trials per implicit or monolithic step
    pub max_iterations: usize,
    /// Convergence tolerance
    pub tolerance: f64,
    /// Fraction of incoming pressure applied per exchange (0 < omega <= 1)
    pub relaxation_factor: f64,
    /// Enable adaptive time stepping
    pub adaptive_timestep: bool,
    /// Minimum time step size
    pub min_dt: f64,
    /// Maximum time step size
    pub max_dt: f64,
}

impl Default for MultiPhysicsConfig {
    fn default() -> Self {
        Self {
            coupling_strategy: SimulationCouplingStrategy::Implicit,
            max_iterations: 20,
            tolerance: 1e-6,
            relaxation_factor: 0.8,
            adaptive_timestep: true,
            min_dt: 1e-9,
            max_dt: 1e-3,
        }
    }
}

/// Interface for physics solvers that can participate in coupling
pub trait CoupledPhysicsSolver: Send + Sync {
    /// Get the physics domain type
    fn domain_type(&self) -> SimulationPhysicsDomain;

    /// Get the computational grid
    fn grid(&self) -> &Grid;

    /// Get current field values
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn get_field(&self, field_name: &str) -> KwaversResult<ArrayView3<'_, f64>>;

    /// Set field values (for coupling updates)
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn set_field(&mut self, field_name: &str, field: ArrayView3<f64>) -> KwaversResult<()>;

    /// Create an isolated trial from the current accepted time level.
    ///
    /// Required for implicit and monolithic exchange between domains. A
    /// trial must retain all integration history, clocks and geometry.
    /// Immutable resources may be shared. Mutating a trial must leave the
    /// original and other trials unaffected, including on error. The solver
    /// adopts the converged trial and drops rejected trials.
    ///
    /// # Errors
    /// The default rejects strong coupling for solvers without trial support.
    /// Explicit, partitioned and independent steps do not require a fork.
    fn fork_for_trial(&self) -> KwaversResult<Box<dyn CoupledPhysicsSolver>> {
        Err(KwaversError::FeatureNotAvailable(format!(
            "Strong coupling requires isolated trial states for {:?}",
            self.domain_type()
        )))
    }

    /// Perform a single time step
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn step(&mut self, dt: f64) -> KwaversResult<()>;

    /// Get coupling source terms from this physics domain
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn get_coupling_source(
        &self,
        target_domain: SimulationPhysicsDomain,
    ) -> KwaversResult<Option<Array3<f64>>>;

    /// Apply coupling source terms to this physics domain
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_coupling_source(
        &mut self,
        source_domain: SimulationPhysicsDomain,
        source: ArrayView3<f64>,
    ) -> KwaversResult<()>;
}
