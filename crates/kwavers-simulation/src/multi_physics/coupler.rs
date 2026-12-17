use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_solver::utilities::interpolation::{ConservationMode, UtilConservativeInterpolator};
use leto::ArrayView3;
use std::collections::BTreeMap;

use super::residual::max_abs_difference;
use super::{CoupledPhysicsSolver, SimulationPhysicsDomain as Domain};

/// Directed, reusable transfer plans. Each plan retains both grid origins.
/// Incoming edges are applied in domain order for deterministic relaxation.
#[derive(Debug, Default)]
pub struct MultiPhysicsFieldCoupler {
    plans: BTreeMap<(Domain, Domain), UtilConservativeInterpolator>,
}

fn check_geometry(actual: &Grid, registered: &Grid) -> KwaversResult<()> {
    if actual.dimensions() != registered.dimensions()
        || actual.spacing() != registered.spacing()
        || actual.origin != registered.origin
    {
        return Err(KwaversError::InvalidInput(
            "Coupling grid changed. Register the coupling again.".into(),
        ));
    }
    Ok(())
}

impl MultiPhysicsFieldCoupler {
    /// Create a field coupler with no directed edges.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a directed transfer. Overlapping subdomains exchange
    /// cell averages on their intersection only: target cells outside the
    /// source box keep their value and partly covered cells relax only their
    /// covered fraction. Check [`Self::source_coverage`] for the fraction of
    /// the source represented.
    ///
    /// # Errors
    /// Rejects self-coupling and invalid grid geometry.
    pub fn add_coupling(
        &mut self,
        source_domain: Domain,
        target_domain: Domain,
        source_grid: &Grid,
        target_grid: &Grid,
    ) -> KwaversResult<()> {
        if source_domain == target_domain {
            return Err(KwaversError::InvalidInput(
                "Coupling requires distinct domains".into(),
            ));
        }
        let plan =
            UtilConservativeInterpolator::new(source_grid, target_grid, ConservationMode::All)?;
        self.plans.insert((source_domain, target_domain), plan);
        Ok(())
    }

    /// Source volume fraction in a registered target, or None for no edge.
    #[must_use]
    pub fn source_coverage(&self, source: Domain, target: Domain) -> Option<f64> {
        self.plans
            .get(&(source, target))
            .map(UtilConservativeInterpolator::source_coverage)
    }

    pub(super) fn edges(&self) -> impl Iterator<Item = (Domain, Domain)> + '_ {
        self.plans.keys().copied()
    }

    pub(super) fn check_source(
        &self,
        source: Domain,
        target: Domain,
        grid: &Grid,
    ) -> KwaversResult<()> {
        check_geometry(grid, self.plan(source, target)?.source_grid())
    }

    fn plan(&self, source: Domain, target: Domain) -> KwaversResult<&UtilConservativeInterpolator> {
        self.plans.get(&(source, target)).ok_or_else(|| {
            KwaversError::InvalidInput(format!("Unregistered coupling {source:?} to {target:?}"))
        })
    }

    /// Borrow both solvers in place so every error path retains ownership.
    pub(super) fn exchange(
        &self,
        solvers: &mut std::collections::HashMap<Domain, Box<dyn CoupledPhysicsSolver>>,
        src: Domain,
        tgt: Domain,
        relaxation: f64,
    ) -> KwaversResult<f64> {
        let [Some(source), Some(target)] = solvers.get_disjoint_mut([&src, &tgt]) else {
            return Err(KwaversError::InvalidInput(format!(
                "Missing solver for {src:?} to {tgt:?}"
            )));
        };
        self.transfer_field(
            src,
            tgt,
            "pressure",
            source.as_ref(),
            target.as_mut(),
            relaxation,
        )
    }

    /// Transfer a live field along a registered edge.
    ///
    /// # Errors
    /// Rejects missing or stale geometry and propagates field update failures.
    pub fn transfer_field(
        &self,
        source_domain: Domain,
        target_domain: Domain,
        field_name: &str,
        source_solver: &dyn CoupledPhysicsSolver,
        target_solver: &mut dyn CoupledPhysicsSolver,
        relaxation: f64,
    ) -> KwaversResult<f64> {
        self.check_source(source_domain, target_domain, source_solver.grid())?;
        self.transfer_field_array(
            source_domain,
            target_domain,
            field_name,
            source_solver.get_field(field_name)?,
            target_solver,
            relaxation,
        )
    }

    /// Transfer a Jacobi snapshot using the registered source geometry.
    /// The source snapshot must correspond to the grid at registration.
    ///
    /// # Errors
    /// Rejects missing plans, changed targets, mismatched shapes, invalid
    /// relaxation or nonfinite updates. Solver errors are propagated.
    pub fn transfer_field_array(
        &self,
        source_domain: Domain,
        target_domain: Domain,
        field_name: &str,
        source_snapshot: ArrayView3<f64>,
        target_solver: &mut dyn CoupledPhysicsSolver,
        relaxation: f64,
    ) -> KwaversResult<f64> {
        if !(relaxation > 0.0 && relaxation <= 1.0) {
            return Err(KwaversError::InvalidInput(
                "Relaxation must be in (0, 1]".into(),
            ));
        }
        let plan = self.plan(source_domain, target_domain)?;
        check_geometry(target_solver.grid(), plan.target_grid())?;
        let mut update = plan.remap(&source_snapshot)?;
        let current = target_solver.get_field(field_name)?;
        if current.shape() != update.shape() {
            return Err(KwaversError::DimensionMismatch(
                "Target field differs from its grid".into(),
            ));
        }
        // Coverage-masked relaxation (#1797): with c the covered fraction of a
        // target cell, remap = c·⟨src⟩ and the update
        //   next = old + ω·(remap − c·old) = ω·(c·⟨src⟩ + (1−c)·old) + (1−ω)·old
        // relaxes only the covered part. Uncovered cells (c = 0) are unchanged;
        // full coverage (c = 1) is the usual ω·src + (1−ω)·old.
        let [nx, ny, nz] = update.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let old = current[[i, j, k]];
                    let covered = plan.target_coverage(i, j, k);
                    let next = &mut update[[i, j, k]];
                    *next = relaxation.mul_add(covered.mul_add(-old, *next), old);
                }
            }
        }
        let residual = max_abs_difference(update.view(), current)?;
        target_solver.set_field(field_name, update.view())?;
        Ok(residual)
    }
}
