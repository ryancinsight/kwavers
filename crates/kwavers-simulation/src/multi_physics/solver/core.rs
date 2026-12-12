//! `SimulationMultiPhysicsSolver` — multi-physics simulation orchestrator.

use kwavers_core::error::{KwaversError, KwaversResult};
use std::collections::HashMap;

use super::super::residual::max_abs_difference;
use super::super::{
    CoupledPhysicsSolver, MultiPhysicsConfig, MultiPhysicsFieldCoupler, SimulationCouplingStrategy,
    SimulationPhysicsDomain,
};

/// Multi-physics simulation orchestrator
pub struct SimulationMultiPhysicsSolver {
    config: MultiPhysicsConfig,
    pub(super) solvers: HashMap<SimulationPhysicsDomain, Box<dyn CoupledPhysicsSolver>>,
    coupler: MultiPhysicsFieldCoupler,
    pub(super) convergence_history: Vec<f64>,
    time_step: usize,
}

impl std::fmt::Debug for SimulationMultiPhysicsSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimulationMultiPhysicsSolver")
            .field("config", &self.config)
            .field("solvers", &format!("{} solvers", self.solvers.len()))
            .field("coupler", &self.coupler)
            .field(
                "convergence_history",
                &format!("{} entries", self.convergence_history.len()),
            )
            .field("time_step", &self.time_step)
            .finish()
    }
}

impl SimulationMultiPhysicsSolver {
    /// Create new multi-physics solver
    #[must_use]
    pub fn new(config: MultiPhysicsConfig) -> Self {
        Self {
            config,
            solvers: HashMap::new(),
            coupler: MultiPhysicsFieldCoupler::new(),
            convergence_history: Vec::new(),
            time_step: 0,
        }
    }

    /// Add a physics solver to the coupled system
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn add_solver(&mut self, solver: Box<dyn CoupledPhysicsSolver>) -> KwaversResult<()> {
        let domain = solver.domain_type();
        if self.solvers.contains_key(&domain) {
            return Err(KwaversError::InvalidInput(format!(
                "Solver for domain {:?} already exists",
                domain
            )));
        }
        self.solvers.insert(domain, solver);
        Ok(())
    }

    /// Add coupling between two physics domains
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn add_coupling(
        &mut self,
        source_domain: SimulationPhysicsDomain,
        target_domain: SimulationPhysicsDomain,
    ) -> KwaversResult<()> {
        let source_solver = self.solvers.get(&source_domain).ok_or_else(|| {
            KwaversError::InvalidInput(format!(
                "Source solver for domain {:?} not found",
                source_domain
            ))
        })?;
        let target_solver = self.solvers.get(&target_domain).ok_or_else(|| {
            KwaversError::InvalidInput(format!(
                "Target solver for domain {:?} not found",
                target_domain
            ))
        })?;
        self.coupler.add_coupling(
            source_domain,
            target_domain,
            source_solver.grid(),
            target_solver.grid(),
        )
    }

    /// Solve coupled multi-physics system for one time step
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn step_coupled(&mut self, dt: f64) -> KwaversResult<f64> {
        self.convergence_history.clear();
        match self.config.coupling_strategy {
            SimulationCouplingStrategy::Explicit => self.solve_explicit_coupling(dt),
            SimulationCouplingStrategy::Implicit => self.solve_implicit_coupling(dt),
            SimulationCouplingStrategy::Partitioned => self.solve_partitioned_coupling(dt),
            SimulationCouplingStrategy::Monolithic => self.solve_monolithic_coupling(dt),
        }
    }

    /// Every edge reads the pre-sweep source. Multiple incoming updates are
    /// relaxed in domain order. Any failed exchange aborts before stepping.
    fn coupled_jacobi_sweep(&mut self, dt: f64) -> KwaversResult<f64> {
        let mut snapshots = HashMap::with_capacity(self.solvers.len());
        for (&domain, solver) in &self.solvers {
            snapshots.insert(domain, solver.get_field("pressure")?.to_contiguous());
        }
        for (src, tgt) in self.coupler.edges() {
            self.coupler
                .check_source(src, tgt, self.solvers[&src].grid())?;
            let target = self
                .solvers
                .get_mut(&tgt)
                .ok_or_else(|| KwaversError::InvalidInput(format!("Missing target {tgt:?}")))?;
            self.coupler.transfer_field_array(
                src,
                tgt,
                "pressure",
                snapshots[&src].view(),
                target.as_mut(),
                self.config.relaxation_factor,
            )?;
        }
        let mut residual = 0.0_f64;
        for (&domain, solver) in &mut self.solvers {
            solver.step(dt)?;
            residual = residual.max(max_abs_difference(
                solver.get_field("pressure")?,
                snapshots[&domain].view(),
            )?);
        }
        self.convergence_history.push(residual);
        Ok(residual)
    }

    /// Iterate the Jacobi sweep to a coupling fixed point (strong coupling).
    fn iterate_coupled_to_fixed_point(&mut self, dt: f64) -> KwaversResult<f64> {
        let mut residual = f64::MAX;
        for _iteration in 0..self.config.max_iterations {
            residual = self.coupled_jacobi_sweep(dt)?;
            if residual < self.config.tolerance {
                break;
            }
        }
        Ok(residual)
    }

    fn solve_explicit_coupling(&mut self, dt: f64) -> KwaversResult<f64> {
        // Loose (staggered-explicit) coupling: exactly one exchange+step sweep.
        self.coupled_jacobi_sweep(dt)
    }

    fn solve_implicit_coupling(&mut self, dt: f64) -> KwaversResult<f64> {
        // Strong (implicit) coupling: sub-iterate the exchange+step sweep to a
        // fixed point within the time step.
        self.iterate_coupled_to_fixed_point(dt)
    }

    fn solve_partitioned_coupling(&mut self, dt: f64) -> KwaversResult<f64> {
        let mut domains: Vec<_> = self.solvers.keys().copied().collect();
        domains.sort_unstable();
        let mut max_residual = 0.0_f64;
        for domain in domains {
            self.solvers
                .get_mut(&domain)
                .ok_or_else(|| KwaversError::InvalidInput(format!("Missing solver {domain:?}")))?
                .step(dt)?;
            for (src, tgt) in self.coupler.edges().filter(|&(src, _)| src == domain) {
                let residual = self.coupler.exchange(
                    &mut self.solvers,
                    src,
                    tgt,
                    self.config.relaxation_factor,
                )?;
                max_residual = max_residual.max(residual);
            }
        }
        self.convergence_history.push(max_residual);
        Ok(max_residual)
    }

    /// Monolithic coupling: simultaneous field exchange + fixed-point iteration.
    ///
    /// Theorem (Matthies & Steindorf 2003, Comput. Struct. 81(8-11):805-812, Theorem 3.1):
    ///   Fixed-point iteration converges when ||C||₂ < 1/(N_domains − 1).
    ///
    /// Algorithm (Jacobi-style, Küttler & Wall 2008, Comput. Mech. 43(1):61-72):
    ///   1. Snapshot all domain fields.
    ///   2. Transfer all inter-domain fields simultaneously (Jacobi, u^k for all sources).
    ///   3. Step each solver with updated coupling forcing.
    ///   4. Compute L∞ residual. Converge or iterate.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    fn solve_monolithic_coupling(&mut self, dt: f64) -> KwaversResult<f64> {
        // Jacobi fixed-point iteration of the shared exchange+step sweep (steps 1–4
        // of the algorithm above). Same per-sweep physics as the implicit strategy.
        self.iterate_coupled_to_fixed_point(dt)
    }

    /// Get convergence history
    #[must_use]
    pub fn convergence_history(&self) -> &[f64] {
        &self.convergence_history
    }

    /// Check if coupling has converged
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[must_use]
    pub fn has_converged(&self) -> bool {
        if self.convergence_history.is_empty() {
            return false;
        }
        let last_residual = *self.convergence_history.last().unwrap();
        last_residual < self.config.tolerance
    }
}
