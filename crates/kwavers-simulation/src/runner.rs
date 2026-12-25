//! Simulation runner — thin solver dispatch orchestration.
//!
//! The runner delegates to per-solver dispatch modules under
//! [`dispatch`]. All shared types live in
//! [`types`](super::types).

use crate::dispatch;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_solver::config::{FftBackend, SolverType};
use kwavers_source::Source as KwaversSource;

use crate::types::{SimulationRunRequest, SimulationRunResult};

/// Owns solver dispatch for simulation requests.
#[derive(Debug, Default)]
pub struct SimulationRunner;

impl SimulationRunner {
    /// Run a prepared CT acoustic plan through a heterogeneous wave solver.
    ///
    /// The prepared grid and material fields replace the request's grid and
    /// medium. The caller supplies calibrated grid sources and/or dynamic
    /// sources using the prepared element geometry and phases. This API does
    /// not infer a physical source pressure from normalized element weights.
    ///
    /// # Errors
    /// Rejects a mismatched grid, non-acoustic solver, thermal coupling, or
    /// nonzero propagation loss with the current lossless FDTD dispatch.
    /// Propagates errors from the selected concrete solver.
    pub fn run_prepared_ct_acoustic(
        plan: &kwavers_physics::acoustics::transcranial::treatment_planning::PreparedCtAcousticPlan,
        request: SimulationRunRequest<'_>,
        sources: Vec<Box<dyn KwaversSource>>,
    ) -> KwaversResult<SimulationRunResult> {
        let grid = plan.grid();
        if request.grid.dimensions() != grid.dimensions()
            || [request.grid.dx, request.grid.dy, request.grid.dz] != [grid.dx, grid.dy, grid.dz]
        {
            return Err(KwaversError::InvalidInput(
                "CT acoustic request grid must match the prepared plan".into(),
            ));
        }
        if request.thermal.is_some()
            || !matches!(request.solver_type, SolverType::PSTD | SolverType::FDTD)
        {
            return Err(KwaversError::FeatureNotAvailable(
                "Prepared CT propagation supports acoustic-only PSTD/FDTD; intrinsic absorption and thermal material parameters require independent qualification".into(),
            ));
        }
        if matches!(request.solver_type, SolverType::FDTD) {
            use kwavers_medium::CoreMedium;
            for i in 0..grid.nx {
                for j in 0..grid.ny {
                    for k in 0..grid.nz {
                        if plan.medium().absorption(i, j, k).into_base() != 0.0 {
                            return Err(KwaversError::FeatureNotAvailable(
                                "Prepared CT FDTD dispatch is lossless; use PSTD for nonzero propagation loss".into(),
                            ));
                        }
                    }
                }
            }
        }
        let request = SimulationRunRequest {
            grid,
            medium: plan.medium(),
            ..request
        };
        Self::run(&request, sources)
    }

    /// Dispatch and run a simulation based on the request config.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` for unsupported solver/config combos.
    /// - Returns `KwaversError::FeatureNotAvailable` for `SolverType::Nonlinear`
    ///   with dynamic sources, which the Westervelt dispatch cannot inject.
    /// - Returns `KwaversError::FeatureNotAvailable` for `SolverType::Hybrid`
    ///   under every `FftBackend`: the runner has no path that hands a
    ///   request's grid source and sensor recording to `HybridSolver`, and it
    ///   does not answer with PSTD.
    /// - Propagates solver creation and runtime errors.
    pub fn run(
        req: &SimulationRunRequest<'_>,
        sources: Vec<Box<dyn KwaversSource>>,
    ) -> KwaversResult<SimulationRunResult> {
        if req.sensor_directivity.is_some()
            && (!matches!(req.solver_type, SolverType::PSTD)
                || req.fft_backend != FftBackend::Leto
                || req.axisymmetric)
        {
            return Err(KwaversError::FeatureNotAvailable(
                "sensor directivity is currently supported only by the Cartesian Leto PSTD solver on 2D grids (nz == 1)"
                    .to_owned(),
            ));
        }
        if !matches!(req.solver_type, SolverType::FDTD | SolverType::PSTD) {
            for source in &sources {
                if source.temporal_channels(req.grid)?.is_some() {
                    return Err(KwaversError::FeatureNotAvailable(
                        "Selected solver cannot represent per-element transmit delays".to_owned(),
                    ));
                }
            }
        }
        match req.solver_type {
            // ── Time-domain acoustic ──────────────────────────────────────────
            SolverType::FDTD => dispatch::fdtd::run(req, sources),
            SolverType::PSTD if req.fft_backend == FftBackend::Leto => {
                if let Some(thermal) = req.thermal {
                    dispatch::pstd::run_with_thermal(req, sources, thermal)
                } else {
                    dispatch::pstd::run(req, sources)
                }
            }
            SolverType::Hybrid => Err(KwaversError::FeatureNotAvailable(
                "SolverType::Hybrid is not supported by SimulationRunner: HybridSolver builds \
                 its inner solvers with an empty grid source and keeps them private, so the \
                 request's grid source and sensor recording cannot reach them; select \
                 SolverType::PSTD or SolverType::FDTD"
                    .to_owned(),
            )),
            #[cfg(feature = "gpu")]
            SolverType::PSTD => dispatch::pstd::run_gpu(req, sources),
            #[cfg(not(feature = "gpu"))]
            SolverType::PSTD => Err(KwaversError::FeatureNotAvailable(
                "FftBackend::Hephaestus requires the `gpu` Cargo feature".to_owned(),
            )),

            // ── Frequency-domain ─────────────────────────────────────────────
            SolverType::Helmholtz => dispatch::helmholtz::run(req),
            SolverType::BEM => dispatch::bem::run(req),

            // ── Discontinuous Galerkin ────────────────────────────────────────
            SolverType::DG => dispatch::dg::run(req),

            // ── Elastic ──────────────────────────────────────────────────────
            SolverType::Elastic => dispatch::elastic::run(req),
            SolverType::ElasticPSTD if req.fft_backend == FftBackend::Hephaestus => {
                Err(KwaversError::FeatureNotAvailable(
                    "ElasticPSTD does not yet support FftBackend::Hephaestus".to_owned(),
                ))
            }
            SolverType::ElasticPSTD => dispatch::elastic_pstd::run(req),

            // ── Nonlinear acoustics ───────────────────────────────────────────
            // The Westervelt dispatch takes only an initial pressure (#1290);
            // dynamic sources would otherwise be dropped.
            SolverType::Nonlinear if !sources.is_empty() => Err(KwaversError::FeatureNotAvailable(
                format!(
                    "SolverType::Nonlinear (Westervelt FDTD) takes only an initial pressure p0; \
                     {} dynamic source(s) were supplied. Select SolverType::PSTD or \
                     SolverType::FDTD with NonlinearConfig enabled",
                    sources.len()
                ),
            )),
            SolverType::Nonlinear => dispatch::nonlinear::run(req),

            // ── Poroelastic ───────────────────────────────────────────────────
            SolverType::Poroelastic => dispatch::poroelastic::run(req),

            // ── Analytical ────────────────────────────────────────────────────
            SolverType::RayleighSommerfeld => dispatch::rayleigh_sommerfeld::run(req),

            // ── Unsupported — these are plugin/external types ─────────────────
            SolverType::KSpaceSecondOrder => Err(KwaversError::InvalidInput(
                "SimulationRunner does not expose the second-order pressure recurrence; select SolverType::PSTD for the coupled first-order solver".into(),
            )),
            SolverType::DiscontinuousGalerkin | SolverType::FEM => Err(KwaversError::InvalidInput(
                "Use SolverType::DG (DiscontinuousGalerkin) or SolverType::Helmholtz (FEM)".into(),
            )),
            SolverType::Auto => Err(KwaversError::InvalidInput(
                "SolverType::Auto is not supported — select a concrete solver type".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests;
