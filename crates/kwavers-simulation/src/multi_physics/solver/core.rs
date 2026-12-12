//! `SimulationMultiPhysicsSolver` — multi-physics simulation orchestrator.

use kwavers_core::error::{KwaversError, KwaversResult, PhysicsError};
use leto::Array3;
use std::collections::HashMap;

use super::super::residual::max_abs_difference;
use super::super::{
    CoupledPhysicsSolver, MultiPhysicsConfig, MultiPhysicsFieldCoupler, SimulationCouplingStrategy,
    SimulationPhysicsDomain,
};

type Solvers = HashMap<SimulationPhysicsDomain, Box<dyn CoupledPhysicsSolver>>;
type Pressures = HashMap<SimulationPhysicsDomain, Array3<f64>>;

/// Multi-physics simulation orchestrator
pub struct SimulationMultiPhysicsSolver {
    config: MultiPhysicsConfig,
    pub(super) solvers: Solvers,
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

    /// Advance by one physical interval. Strong coupling evaluates each
    /// iterate from the same accepted state and commits only on convergence.
    /// With no edges there is no interface residual to iterate. During
    /// strong exchange the incoming pressure fraction is applied to each
    /// fresh target state. The previous trial supplies source pressures only.
    /// Explicit, partitioned and independent steps run directly in place.
    ///
    /// # Errors
    /// Rejects invalid step sizes, unusable iteration controls, missing trial
    /// support and nonconvergence. Propagates solver and transfer errors.
    pub fn step_coupled(&mut self, dt: f64) -> KwaversResult<f64> {
        self.convergence_history.clear();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "Time step must be finite and positive".into(),
            ));
        }
        let residual = match self.config.coupling_strategy {
            SimulationCouplingStrategy::Explicit => {
                let mut snapshots = self.pressures()?;
                let residual = Self::jacobi_sweep::<false>(
                    &self.coupler,
                    &mut self.solvers,
                    &mut snapshots,
                    self.config.relaxation_factor,
                    dt,
                )?;
                self.convergence_history.push(residual);
                residual
            }
            SimulationCouplingStrategy::Implicit | SimulationCouplingStrategy::Monolithic => {
                self.iterate_coupled_to_fixed_point(dt)?
            }
            SimulationCouplingStrategy::Partitioned => self.solve_partitioned_coupling(dt)?,
        };
        self.time_step += 1;
        Ok(residual)
    }

    fn pressures(&self) -> KwaversResult<Pressures> {
        self.solvers
            .iter()
            .map(|(&domain, solver)| Ok((domain, solver.get_field("pressure")?.to_contiguous())))
            .collect()
    }

    /// Each edge reads the preceding pressure iterate. Only the pressure
    /// guesses are refreshed between trials, never the accepted solver state.
    fn jacobi_sweep<const UPDATE_GUESSES: bool>(
        coupler: &MultiPhysicsFieldCoupler,
        solvers: &mut Solvers,
        guesses: &mut Pressures,
        relaxation: f64,
        dt: f64,
    ) -> KwaversResult<f64> {
        for (src, tgt) in coupler.edges() {
            coupler.check_source(src, tgt, solvers[&src].grid())?;
            let target = solvers
                .get_mut(&tgt)
                .ok_or_else(|| KwaversError::InvalidInput(format!("Missing target {tgt:?}")))?;
            coupler.transfer_field_array(
                src,
                tgt,
                "pressure",
                guesses[&src].view(),
                target.as_mut(),
                relaxation,
            )?;
        }
        let mut residual = 0.0_f64;
        for (&domain, solver) in solvers {
            solver.step(dt)?;
            let next = solver.get_field("pressure")?;
            let previous = guesses.get_mut(&domain).ok_or_else(|| {
                KwaversError::InvalidInput(format!("Missing pressure {domain:?}"))
            })?;
            residual = residual.max(max_abs_difference(next, previous.view())?);
            if UPDATE_GUESSES {
                previous.assign(&next);
            }
        }
        Ok(residual)
    }

    fn iterate_coupled_to_fixed_point(&mut self, dt: f64) -> KwaversResult<f64> {
        if self.coupler.edges().next().is_none() {
            for solver in self.solvers.values_mut() {
                solver.step(dt)?;
            }
            self.convergence_history.push(0.0);
            return Ok(0.0);
        }
        if self.config.max_iterations == 0
            || !self.config.tolerance.is_finite()
            || self.config.tolerance <= 0.0
        {
            return Err(KwaversError::InvalidInput(
                "Strong coupling needs a positive budget and finite positive tolerance".into(),
            ));
        }
        let mut guesses = self.pressures()?;
        let mut residual = f64::INFINITY;
        for _ in 0..self.config.max_iterations {
            let mut trial = Solvers::with_capacity(self.solvers.len());
            for (&domain, accepted) in &self.solvers {
                let candidate = accepted.fork_for_trial()?;
                if candidate.domain_type() != domain {
                    return Err(KwaversError::InvalidInput(
                        "Trial changed physics domain".into(),
                    ));
                }
                trial.insert(domain, candidate);
            }
            residual = Self::jacobi_sweep::<true>(
                &self.coupler,
                &mut trial,
                &mut guesses,
                self.config.relaxation_factor,
                dt,
            )?;
            self.convergence_history.push(residual);
            if residual < self.config.tolerance {
                self.solvers = trial;
                return Ok(residual);
            }
        }
        Err(PhysicsError::ConvergenceFailure {
            solver: "Coupled fixed point".into(),
            iterations: self.config.max_iterations,
            residual,
        }
        .into())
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
