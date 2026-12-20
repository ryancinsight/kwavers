//! Elastic / shear-wave full-waveform inversion (ADR 033).
//!
//! Adjoint-state FWI that reconstructs the Lamé shear modulus `μ(x)` from
//! post-burst shear-wave displacement data, closing the Ch26 §26 / Ch11 §11.14
//! "not implemented" disclosure. It is the full-waveform refinement of the
//! linear [`super::ShearWaveInversion`] (`c_S` → `μ = ρ c_S²`): where the linear
//! method resolves a smooth shear-speed map, the FWI resolves sub-wavelength
//! stiffness contrast by fitting the entire waveform.
//!
//! ## Method
//!
//! Mirrors the acoustic [`crate::inverse::fwi`] control flow
//! (forward → residual → adjoint → gradient → regularize → line search) with the
//! elastic physics swapped in:
//!
//! 1. **Forward** — the [`ElasticWaveSolver`] is run over the current `μ` map
//!    from a localized shear-wave source (point forces), recording the
//!    displacement traces `d_syn(x_r, t)` at the receivers.
//! 2. **Adjoint** — the per-component, time-reversed displacement residual is
//!    injected at the receivers as a body force and run through the *same*
//!    elastic solver (the elastic operator is self-adjoint), yielding the adjoint
//!    field `λ`.
//! 3. **Gradient** — the shear-modulus sensitivity kernel (Tromp, Tape & Liu
//!    2005; Köhn 2011)
//!    `K_μ(x) = −∫ Σ_ij (∂_i u_j + ∂_j u_i)_fwd (∂_i u_j + ∂_j u_i)_adj dt`
//!    assembled by a strain cross-correlation imaging condition.
//!
//! ## Scope
//!
//! 2-D plane strain (`nz = 1`) and full 3-D, with `μ` as the only inversion
//! parameter (`ρ` and `λ` remain fixed from the medium).
//! The forward displacement history is stored (`O(n_steps·N)`): the PML +
//! velocity-Verlet stepping is **not** time-reversible, so the acoustic
//! self-adjoint reconstruction trick (ADR 016) does not apply. Adjoint states
//! are consumed by the gradient kernel as they are produced, retaining only
//! `O(N)` adjoint state. Forward checkpointing and joint `λ/ρ` are deferred; the
//! PyO3 binding, L-BFGS optimizer, and 3-D kernel are implemented (ADR 033).

pub mod acquisition;
mod gradient;
mod inversion;
#[cfg(test)]
mod tests;

pub use acquisition::{
    four_side_transmission_acquisition, reconstruct_lesion_transmission, ForceAxis,
    TransmissionFwiParams,
};

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_math::inverse_problems::{GridGraph, RegularizationWeight};
use kwavers_medium::Medium;
use leto::Array3;

use crate::forward::elastic::swe::types::ElasticDisplacementSnapshot;
use crate::forward::elastic::swe::{ElasticPointForce, ElasticWaveConfig, ElasticWaveSolver};

/// Per-receiver, per-step displacement traces: `traces[receiver][step] = [ux, uy, uz]`.
pub type ReceiverTraces = Vec<Vec<[f64; 3]>>;

/// Configuration for the elastic shear-wave FWI.
#[derive(Debug, Clone)]
pub struct ElasticFwiConfig {
    /// Number of forward/adjoint time steps.
    pub n_steps: usize,
    /// Time step \\[s\] (fixed; obtain a stable value from
    /// [`ElasticWaveSolver::recommended_timestep`]).
    pub dt: f64,
    /// Receiver grid indices where displacement is recorded / residual injected.
    pub receivers: Vec<(usize, usize, usize)>,
    /// Forward shear-wave source (point forces).
    pub source: Vec<ElasticPointForce>,
    /// Lower clamp on the reconstructed shear modulus \\[Pa\].
    pub mu_min: f64,
    /// Upper clamp on the reconstructed shear modulus \\[Pa\].
    pub mu_max: f64,
    /// Maximum descent iterations.
    pub iterations: usize,
    /// Initial line-search step (multiplies the max-norm-normalized gradient).
    pub step_size: f64,
    /// Tikhonov weight `λ_Tik` penalizing departure from the starting model.
    pub tikhonov_weight: f64,
    /// Isotropic total-variation weight `λ_TV` (edge-preserving smoothing)
    /// of `λ_TV·Σ_c √(|∇μ|²_c + ε)`. A [`RegularizationWeight::Physical`]
    /// weight takes `∇μ` as the forward differences divided by the grid
    /// spacing (kwavers-math `GridGraph`, kwavers#1876): objective per Pa/m
    /// per cell, independent of the resolution, with `ε` in (Pa/m)². A
    /// [`RegularizationWeight::PerCell`] weight takes the differences per
    /// cell (Pa, `ε` in Pa²), as before kwavers#1876. Off by default.
    pub tv_weight: RegularizationWeight,
    /// Radius \[cells] within which the gradient is zeroed around every source
    /// and receiver, suppressing the near-singular strain imprint that would
    /// otherwise dominate the max-norm-normalized descent step.
    pub mute_radius: usize,
    /// Illumination-preconditioner floor as a fraction of the peak forward
    /// strain-energy (`ε` in `g̃ = K_μ/(W + ε·max W)`). Stabilizes division in
    /// dark regions; typical `1e-2`. Set `0` to use the raw gradient.
    pub precond_eps: f64,
}

impl ElasticFwiConfig {
    /// Construct a configuration with regularization disabled and sensible
    /// optimization defaults (10 iterations, unit step, μ ∈ \[1 kPa, 1 MPa]).
    #[must_use]
    pub fn new(
        n_steps: usize,
        dt: f64,
        receivers: Vec<(usize, usize, usize)>,
        source: Vec<ElasticPointForce>,
    ) -> Self {
        Self {
            n_steps,
            dt,
            receivers,
            source,
            mu_min: 1.0e3,
            mu_max: 1.0e6,
            iterations: 10,
            step_size: 1.0,
            tikhonov_weight: 0.0,
            tv_weight: RegularizationWeight::OFF,
            mute_radius: 3,
            precond_eps: 1.0e-2,
        }
    }
}

/// Adjoint-state elastic shear-wave FWI engine (ADR 033).
///
/// Owns the [`ElasticWaveSolver`] (carrying the fixed `λ`, `ρ` and the current
/// `μ` estimate) and the observed receiver data. Build it with [`Self::new`],
/// then call [`Self::run`] to reconstruct `μ`.
#[derive(Debug)]
pub struct ElasticFwi {
    solver: ElasticWaveSolver,
    config: ElasticFwiConfig,
    observed: ReceiverTraces,
    /// Starting model, retained as the Tikhonov reference.
    mu_start: Array3<f64>,
    /// Grid spacing `(dx, dy, dz)` \\[m\] for the strain operators.
    grid_spacing: (f64, f64, f64),
    /// The difference graph of the TV prior, in the units of
    /// [`ElasticFwiConfig::tv_weight`].
    tv_graph: GridGraph<3>,
}

impl ElasticFwi {
    /// Build the engine. `base_medium` supplies the fixed `λ`/`ρ` (its `μ` is
    /// overridden by `mu_start`, the inversion's starting model); `observed` is
    /// the measured/synthesized receiver data the inversion fits.
    ///
    /// # Errors
    /// Propagates solver construction errors; errors if `mu_start` does not match
    /// the grid shape.
    pub fn new(
        grid: &Grid,
        swe_config: ElasticWaveConfig,
        base_medium: &dyn Medium,
        mu_start: Array3<f64>,
        observed: ReceiverTraces,
        config: ElasticFwiConfig,
    ) -> KwaversResult<Self> {
        let mut solver = ElasticWaveSolver::new(grid, base_medium, swe_config)?;
        solver.set_mu(&mu_start)?;
        let (dx, dy, dz) = grid.spacing();
        let tv_graph = GridGraph::new(mu_start.shape(), config.tv_weight.spacing([dx, dy, dz]))?;
        Ok(Self {
            solver,
            config,
            observed,
            mu_start,
            grid_spacing: grid.spacing(),
            tv_graph,
        })
    }

    /// Synthesize observed receiver data: run a forward shear-wave simulation
    /// over the true model `mu_true` and sample displacement at the receivers.
    /// `base_medium` supplies `λ`/`ρ`; the source, receivers, step count and `dt`
    /// are taken from `config` (so the synthetic acquisition matches the
    /// inversion exactly).
    ///
    /// # Errors
    /// Propagates solver construction / propagation errors.
    pub fn synthesize_observed(
        grid: &Grid,
        swe_config: ElasticWaveConfig,
        base_medium: &dyn Medium,
        mu_true: &Array3<f64>,
        config: &ElasticFwiConfig,
    ) -> KwaversResult<ReceiverTraces> {
        let mut solver = ElasticWaveSolver::new(grid, base_medium, swe_config)?;
        solver.set_mu(mu_true)?;
        solver.propagate_point_forces_recording(
            config.n_steps,
            config.dt,
            &config.source,
            &config.receivers,
        )
    }

    /// Current shear-modulus estimate `μ` \\[Pa\].
    #[must_use]
    pub fn mu(&self) -> &Array3<f64> {
        self.solver.mu()
    }

    /// L2 data misfit `J = (Δt/2) Σ_r Σ_n Σ_c (d_syn − d_obs)²` at the model `mu`.
    ///
    /// Runs a single forward simulation; does not touch the gradient.
    ///
    /// # Errors
    /// Propagates solver errors; errors if `mu` does not match the grid shape.
    pub fn forward_misfit(&mut self, mu: &Array3<f64>) -> KwaversResult<f64> {
        self.solver.set_mu(mu)?;
        let syn = self.solver.propagate_point_forces_recording(
            self.config.n_steps,
            self.config.dt,
            &self.config.source,
            &self.config.receivers,
        )?;
        Ok(l2_misfit(&syn, &self.observed, self.config.dt))
    }
}

/// Sample per-receiver displacement traces from a forward/adjoint history.
pub(super) fn sample_receivers(
    history: &[ElasticDisplacementSnapshot],
    receivers: &[(usize, usize, usize)],
) -> ReceiverTraces {
    receivers
        .iter()
        .map(|&(i, j, k)| {
            history
                .iter()
                .map(|f| [f.ux[[i, j, k]], f.uy[[i, j, k]], f.uz[[i, j, k]]])
                .collect()
        })
        .collect()
}

/// L2 displacement misfit `J = (Δt/2) Σ_r Σ_n Σ_c (syn − obs)²`.
pub(super) fn l2_misfit(syn: &ReceiverTraces, obs: &ReceiverTraces, dt: f64) -> f64 {
    let mut acc = 0.0;
    for (sr, or) in syn.iter().zip(obs.iter()) {
        for (sn, on) in sr.iter().zip(or.iter()) {
            for c in 0..3 {
                let d = sn[c] - on[c];
                acc += d * d;
            }
        }
    }
    0.5 * dt * acc
}
