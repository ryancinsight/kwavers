//! Smith & Wang (2022) transient rectified-diffusion flux.
//!
//! # Mathematical specification
//!
//! Smith & Wang solved the leading-order inner (boundary-layer)
//! problem for the dissolved-gas concentration exactly, without
//! neglecting the convection associated with the bubble volume
//! oscillations (Plesset–Zwick Lagrangian variable). The
//! concentration gradient at the bubble wall is (their eq. (3.26))
//!
//! ```text
//!   ∂c₀/∂x (0,t) = −(1/√π) [ f(0) {∫₀ᵗ R₀⁴ dη}^(−1/2)
//!                 + ∫₀ᵗ f′(ξ) {∫_ξᵗ R₀⁴ dη}^(−1/2) dξ ]
//! ```
//!
//! and the gas mass obeys their eq. (3.28). The first term is a
//! slowly fading memory of the initial wall concentration; the
//! second is the **history term**: the whole preceding history of
//! the wall concentration, weighted by the accumulated `∫R⁴`
//! (the area/shell weighting). In dimensional molar form, with
//! `R̂ = R/R_ref` the radius relative to the reference (initial
//! equilibrium) radius, `A(t) = ∫₀ᵗ R̂⁴ dt` [s] the transformed
//! time, and `F(t) = C_w(t) − C_i` the wall-minus-far-field
//! concentration [mol/m³], the flux implemented here is
//!
//! ```text
//!   dn/dt = −4√π √D R_ref² R̂(t)⁴
//!           [ F(0)/√A(t) + ∫₀ᵗ F′(ξ)/√(A(t) − A(ξ)) dξ ]   [mol/s]
//! ```
//!
//! Checks: for constant `R` and constant `F` this reduces exactly
//! to the Epstein–Plesset transient flux
//! `−4√π √D R² F/√t` (the `1/√(πDt)` kernel of the parent law).
//! It is also the time derivative of the Kreider et al. (2011)
//! Eller–Flynn convolution, eq. (14), implemented in
//! [`super::super::kreider_convolution`] — the two are the same
//! Abel-kernel law in integrated and differential form (Kreider's
//! prefactor there was verified by derivation against the
//! Epstein–Plesset transient). This component implements the
//! Smith & Wang differential form as published, driven by an
//! externally supplied radius and wall-concentration history.
//!
//! The wall concentration follows Henry's law at the instantaneous
//! gas pressure, `C_w = p_g/k_H` (Smith & Wang eq. (2.5)); the
//! caller supplies `C_w` (or `F`) per step, from whatever bubble
//! dynamics it integrates — this component deliberately does not
//! duplicate the Rayleigh–Plesset/Keller–Miksis dynamics the crate
//! already has. Smith & Wang's own model uses the adiabatic
//! polytropic index `κ = γ` in `p_g`; the thermal `κ` of the parent
//! Eller–Flynn core is an equally valid caller choice and is what
//! the Eller (1969) benchmark composition in the validation record
//! uses.
//!
//! # Numerics
//!
//! Product integration: `F` is piecewise linear between steps and
//! `R̂⁴` piecewise constant (trapezoidal step mean), so every
//! segment's contribution is analytic:
//! `(2 g_k/q_k)(√(A − A_k) − √(A − A_{k+1}))` with `g_k`, `q_k`
//! the segment slopes of `F` and `A`. The scheme's error against
//! the exact Abel integral is `O(dt^{3/2})` (the standard order
//! for weakly singular kernels), verified in the validation
//! record by step halving and by a manufactured sinusoidal-`F`
//! solution at constant radius.
//!
//! The history is carried **exactly** — there is deliberately no
//! block compression of the nodal history. Two compression
//! schemes (endpoint ramps and mean-preserving three-node tents)
//! were implemented and tested against the exact history in the
//! 2026-11-29 validation record; both corrupted the flux
//! (cycle-mean rates oscillating by tens of µm/min against the
//! exact history's smooth decay, the error growing with the
//! number of compression passes). The reason is structural: the
//! cycle-mean flux is a small residue of large, cancelling
//! oscillatory contributions, and the slowly decaying
//! `(A − A′)^(−1/2)` kernel keeps every old cycle's intra-cycle
//! shape relevant, so no local merge of nodal values is safe.
//! (The Kreider history in this crate *can* compress, because it
//! stores segment-constant `F` and evaluates the *integrated*
//! convolution, whose span-weighted block mean is an exactly
//! associative statistic; the differential form here has no such
//! statistic.) Evaluation is therefore `O(nodes)` per flux sample
//! and a full run is `O(steps × nodes)`; for long integrations,
//! step finely with [`SmithWangHistory::add_step_deferred`] and
//! evaluate the flux only at the cadence the caller needs.
//!
//! A memory limit may be imposed ([`SmithWangHistory::set_memory_limit`]):
//! history older than the limit is dropped and the kernel rebased
//! at the window start, which is the composition of this law with
//! Church's (1988) streaming renewal (see
//! [`super::microstreaming`]); the composition is this crate's, the
//! two ingredients are published. The truncation is a hard window
//! (segment granularity), not a compression, and is exact for the
//! truncated integral it defines.
//!
//! # Validity regime and status
//!
//! - Large mass-transfer Péclet number (`Pe = UR_ref/D >> 1`;
//!   `8×10⁴–3×10⁵` at the Eller benchmark).
//! - Inner-region validity: elapsed time short compared with the
//!   outer-region diffusion time `R_ref²/D` (Smith & Wang's
//!   `t << Pe` in their scaling). The long-time extension with the
//!   outer-region diffusion equation (Smith & Wang 2022, JFM 951,
//!   A12, §3.6) is **not** implemented here; beyond `R_ref²/D` this
//!   flux overstates the memory of the initial transient.
//! - Spherical bubble, no phase change, Henry-law wall condition.
//! - Validation status: the flux kernel is verified against the
//!   Epstein–Plesset transient reduction (exact) and composed
//!   against Eller (1969) in the 2026-11-29 validation record
//!   (`MICROSTREAMING_TRANSIENT_2026-11-29.md`); Smith & Wang's own
//!   figure 3 reports excellent agreement with Eller up to
//!   `R_eqi = 55 µm` for their full two-ODE system (with their
//!   `C_sat` chosen to fit the ≈ 27 µm threshold radius — a fit in
//!   the paper, not reproduced here).
//!
//! # References
//! - Smith, W. R., & Wang, Q. (2022). "A theoretical model for the
//!   growth of spherical bubbles by rectified diffusion".
//!   *J. Fluid Mech.*, 939, A28. doi:10.1017/jfm.2022.218.
//! - Smith, W. R., & Wang, Q. (2022). "A tractable mathematical
//!   model for rectified diffusion". *J. Fluid Mech.*, 951, A12.
//!   doi:10.1017/jfm.2022.849 (long-time extension; not implemented).
//! - Peñas-López, P., Parrales, M. A., Rodríguez-Rodríguez, J., &
//!   van der Meer, D. (2016). History-term flux without convection.

/// Smith & Wang (2022) transient molar-flux history for one bubble.
///
/// Feed steps with [`SmithWangHistory::add_step`]; each returns the
/// instantaneous molar flux `dn/dt` [mol/s] at the end of the step
/// (positive = into the bubble). The history is carried across all
/// steps — nothing resets at a cycle boundary.
#[derive(Debug, Clone)]
pub struct SmithWangHistory {
    /// Reference (initial equilibrium) radius `R_ref` [m].
    reference_radius: f64,
    /// Gas diffusivity in the liquid `D` [m²/s].
    diffusivity: f64,
    /// Far-field dissolved-gas concentration `C_i` [mol/m³].
    far_field_concentration: f64,
    /// Node times `t_k` [s].
    t_nodes: Vec<f64>,
    /// Transformed times `A_k = ∫₀^{t_k} R̂⁴ dt` [s].
    a_nodes: Vec<f64>,
    /// Wall driving differences `F_k = C_w(t_k) − C_i` [mol/m³].
    f_nodes: Vec<f64>,
    /// Radius at the current node [m].
    last_radius: f64,
    /// Last computed molar flux [mol/s].
    flux: f64,
    /// Optional memory limit [s] (Church renewal composition).
    memory_limit: Option<f64>,
}

impl SmithWangHistory {
    /// New empty history for a bubble of reference radius
    /// `reference_radius` \[m\], gas diffusivity `diffusivity`
    /// [m²/s], and far-field concentration `far_field_concentration`
    /// [mol/m³]. The initial node is `t = 0`, `R = R_ref`, with the
    /// wall concentration set by the first step's start value —
    /// pass the initial wall concentration to
    /// [`SmithWangHistory::set_initial_wall_concentration`] before
    /// stepping if it differs from the far-field value (it sets
    /// `F(0)`, the fading-memory term).
    ///
    /// Degenerate inputs (non-positive radius or diffusivity) yield
    /// a history whose flux is always zero.
    #[must_use]
    pub fn new(
        reference_radius: f64,        // [m]
        diffusivity: f64,             // [m²/s]
        far_field_concentration: f64, // [mol/m³]
    ) -> Self {
        Self {
            reference_radius,
            diffusivity,
            far_field_concentration,
            t_nodes: vec![0.0],
            a_nodes: vec![0.0],
            f_nodes: vec![0.0],
            last_radius: reference_radius,
            flux: 0.0,
            memory_limit: None,
        }
    }

    /// Set the initial wall driving difference via the wall
    /// concentration at `t = 0` [mol/m³] (sets `F(0)` before any
    /// step is taken; a no-op after stepping has begun).
    pub fn set_initial_wall_concentration(&mut self, wall_concentration: f64) {
        if self.t_nodes.len() == 1 {
            self.f_nodes[0] = wall_concentration - self.far_field_concentration;
        }
    }

    /// Impose (or clear) a memory limit \[s\]: when the flux is
    /// evaluated, history older than the limit is dropped and the
    /// kernel is rebased at the window start (segment granularity).
    /// This is Church's (1988) streaming-renewal composition; see
    /// the module docs.
    pub fn set_memory_limit(&mut self, memory_limit: Option<f64>) {
        self.memory_limit = memory_limit.filter(|m| *m > 0.0);
    }

    /// Elapsed time \[s\].
    #[must_use]
    pub fn elapsed(&self) -> f64 {
        *self.t_nodes.last().unwrap_or(&0.0)
    }

    /// Transformed time `A = ∫R̂⁴ dt` \[s\].
    #[must_use]
    pub fn transformed_time(&self) -> f64 {
        *self.a_nodes.last().unwrap_or(&0.0)
    }

    /// Last computed molar flux `dn/dt` [mol/s].
    #[must_use]
    pub fn flux(&self) -> f64 {
        self.flux
    }

    /// Number of stored history nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.t_nodes.len()
    }

    /// Advance one step: over `dt` \[s\] the bubble radius moves to
    /// `radius` \[m\] (from the previous step's radius) and the wall
    /// concentration at the end of the step is `wall_concentration`
    /// [mol/m³] (Henry's law at the instantaneous gas pressure).
    /// Returns the molar flux `dn/dt` [mol/s] at the end of the
    /// step; positive means gas enters the bubble.
    pub fn add_step(
        &mut self,
        radius: f64,             // [m]
        wall_concentration: f64, // [mol/m³]
        dt: f64,                 // [s]
    ) -> f64 {
        if self.reference_radius <= 0.0 || self.diffusivity <= 0.0 || dt <= 0.0 {
            self.flux = 0.0;
            return self.flux;
        }
        let r_ref = self.reference_radius;
        let q_prev = (self.last_radius / r_ref).powi(4);
        let q_next = (radius / r_ref).powi(4);
        let q_mean = 0.5 * (q_prev + q_next);
        let t_new = self.elapsed() + dt;
        let a_new = self.transformed_time() + q_mean * dt;
        self.t_nodes.push(t_new);
        self.a_nodes.push(a_new);
        self.f_nodes
            .push(wall_concentration - self.far_field_concentration);
        self.last_radius = radius;
        self.flux = self.evaluate_flux();
        self.flux
    }

    /// Advance one step **without** evaluating the flux: appends
    /// the node (same arguments as [`SmithWangHistory::add_step`])
    /// and returns nothing. For callers stepping the dynamics much
    /// more finely than they need flux samples; evaluate with
    /// [`SmithWangHistory::current_flux`] at the desired cadence.
    pub fn add_step_deferred(
        &mut self,
        radius: f64,             // [m]
        wall_concentration: f64, // [mol/m³]
        dt: f64,                 // [s]
    ) {
        if self.reference_radius <= 0.0 || self.diffusivity <= 0.0 || dt <= 0.0 {
            return;
        }
        let r_ref = self.reference_radius;
        let q_prev = (self.last_radius / r_ref).powi(4);
        let q_next = (radius / r_ref).powi(4);
        let q_mean = 0.5 * (q_prev + q_next);
        let t_new = self.elapsed() + dt;
        let a_new = self.transformed_time() + q_mean * dt;
        self.t_nodes.push(t_new);
        self.a_nodes.push(a_new);
        self.f_nodes
            .push(wall_concentration - self.far_field_concentration);
        self.last_radius = radius;
    }

    /// Evaluate the flux at the current node and return it
    /// [mol/s]. Also updates [`SmithWangHistory::flux`].
    pub fn current_flux(&mut self) -> f64 {
        self.flux = self.evaluate_flux();
        self.flux
    }

    /// Evaluate the Smith & Wang flux at the current node.
    fn evaluate_flux(&self) -> f64 {
        let n = self.t_nodes.len();
        if n < 2 {
            return 0.0;
        }
        let a_now = self.a_nodes[n - 1];
        let t_now = self.t_nodes[n - 1];
        // Window start (memory limit): first node at or after
        // t_now - limit; the kernel is rebased there.
        let start = match self.memory_limit {
            Some(limit) => {
                let t_min = t_now - limit;
                let mut j = 0;
                while j < n - 1 && self.t_nodes[j] < t_min {
                    j += 1;
                }
                j
            }
            None => 0,
        };
        let a_span = a_now - self.a_nodes[start];
        if a_span <= 0.0 {
            return 0.0;
        }
        // Fading-memory term.
        let mut bracket = self.f_nodes[start] / a_span.sqrt();
        // History term: analytic per segment (piecewise-linear F,
        // piecewise-constant q = dA/dt).
        for k in start..n - 1 {
            let dt_k = self.t_nodes[k + 1] - self.t_nodes[k];
            let da_k = self.a_nodes[k + 1] - self.a_nodes[k];
            if dt_k <= 0.0 || da_k <= 0.0 {
                continue;
            }
            let g_k = (self.f_nodes[k + 1] - self.f_nodes[k]) / dt_k;
            let q_k = da_k / dt_k;
            bracket += (2.0 * g_k / q_k)
                * ((a_now - self.a_nodes[k]).sqrt() - (a_now - self.a_nodes[k + 1]).sqrt());
        }
        let r_hat = self.last_radius / self.reference_radius;
        -4.0 * std::f64::consts::PI.sqrt()
            * self.diffusivity.sqrt()
            * self.reference_radius
            * self.reference_radius
            * r_hat.powi(4)
            * bracket
    }
}
