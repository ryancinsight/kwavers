//! Transient bilayer-sonophore dynamics — the full leaflet Rayleigh–Plesset ODE
//! (Plaksin et al. 2014, Eq. 2; PySONIC `BilayerSonophore.derivatives`).
//!
//! This solves the *exact* inertial/viscous leaflet dynamics, removing the
//! quasi-static approximation of [`super::pressures`]. The state is
//! `[U, Z, n_g]` (apex velocity, deflection, intramembrane gas content) and the
//! equations are reproduced verbatim from the reference implementation:
//!
//! ```text
//! dU/dt = P_tot/(ρ_L·|R|) − 3U²/(2R)              (accP + accNL)
//! dZ/dt = U
//! dn_g/dt = 2·S(Z)·D_gl·(C₀ − P_g/k_H)/ξ          (gas flux)
//! P_tot = P_M + P_g − P₀ − P_ac + P_E + P_V + P_elec
//! P_V   = −12·U·δ₀·μ_S/R² − 4·U·μ_L/|R|
//! ```
//!
//! with `R(Z) = (a²+Z²)/(2Z)`, `S(Z) = π(a²+Z²)`, the intermolecular `P_M`
//! (quadrature), elastic `P_E = −k_A(Z/a)²/R`, electrical `P_elec`, and gas `P_g`
//! pressures of [`super::pressures`] (all exact Plaksin/PySONIC expressions).
//!
//! # Z = 0 handling (exact, no assumption)
//!
//! At the flat membrane `R→∞`, so the acceleration vanishes and `Z=0` is a fixed
//! point. The reference resolves this *not* by regularising the equation but by
//! **seeding** the integration with the quasi-static deflection at the first
//! sub-step, `Z(0) = balanced_deflection(P_ac(dt))` (PySONIC
//! `computeInitialDeflection`/`balancedefQS`). The seed is an exact root of the
//! quasi-steady balance, and the steady-state cycle is independent of it (the
//! transient decays under the viscous terms). `Z` is clamped to
//! `Z_min = −0.49·Δ` (the critical compression), matching the reference.
//!
//! # References
//!
//! - Plaksin, M., Shoham, S. & Kimmel, E. (2014). *Phys. Rev. X* 4, 011004 (Eq. 2).
//! - Lemaire, T. et al. (2019). *J. Neural Eng.* 16, 046007 (PySONIC `bls.py`).

use super::super::intramembrane_cavitation::{CapacitanceSource, PhaseCycle};
use super::capacitance::bls_capacitance;
use super::pressures::{
    curvature_radius, elastic_pressure, elastic_tension, electrical_pressure, gas_pressure,
    initial_gas_mol, molecular_pressure, rest_gap, A_RADIUS_M, C0_MOL_M3, DELTA0_M, DGL_M2_S,
    KH_PA_M3_MOL, MU_L_PA_S, MU_S_PA_S, P0_PA, RHO_L_KG_M3, XI_M,
};
use std::f64::consts::PI;

/// Flow (transport / dissipation) parameters of the transient leaflet ODE —
/// the subset of the BLS parameter set that enters the *rate* terms
/// (inertia, viscous loss, gas exchange), as opposed to the equilibrium
/// pressure terms of [`super::pressures`], whose constants are shared.
///
/// Three named parameter sets are provided:
///
/// - [`FlowParameters::reference`] — the PySONIC reference-implementation
///   values compiled into [`super::pressures`] (`μ_L = 7×10⁻⁴ Pa·s`,
///   `ρ_L = 1075 kg/m³`, `D_gl = 3.68×10⁻⁹ m²/s`,
///   `k_H = 1.613×10⁵ Pa·m³/mol`). This is the default and preserves the
///   behaviour validated against Plaksin Fig. 1.
/// - [`FlowParameters::table_si`] — the values printed in Plaksin et al.
///   (2014) Supplemental Table SI (`μ_L = 0.7×10⁻³ Pa·s`,
///   `ρ_L = 1028 kg/m³`, `D_a = 3×10⁻⁹ m²/s`,
///   `k_a = 1.63×10⁵ Pa·m³/mol`).
/// - [`FlowParameters::viscosity_augmented`] — Table SI with the
///   surrounding-medium viscosity slot `μ_L` set to **0.27 Pa·s**, the
///   value fitted once to the Ye et al. thresholds and then independently
///   corroborated by bilayer-core microviscosity measurements (Plaksin,
///   Kimmel & Shoham, npj Acoustics 2, 45 (2026)). The leaflet viscosity
///   `μ_S = 0.035 Pa·s` is a *different* slot and is never rescaled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowParameters {
    /// Surrounding-medium density `ρ_L` [kg/m³] (inertial term).
    pub rho_l_kg_m3: f64,
    /// Leaflet dynamic viscosity `μ_S` [Pa·s] (leaflet viscous loss).
    pub mu_s_pa_s: f64,
    /// Surrounding-medium dynamic viscosity `μ_L` [Pa·s] (fluid viscous
    /// loss). This is the slot the npj viscosity augmentation occupies.
    pub mu_l_pa_s: f64,
    /// Dissolved-gas diffusivity `D_gl` [m²/s] (gas exchange).
    pub d_gl_m2_s: f64,
    /// Henry constant `k_H` [Pa·m³/mol] (gas exchange equilibrium).
    pub k_h_pa_m3_mol: f64,
    /// Dissolved-gas molar concentration `C₀` [mol/m³].
    pub c0_mol_m3: f64,
    /// Gas boundary-layer thickness `ξ` `m`.
    pub xi_m: f64,
}

impl FlowParameters {
    /// PySONIC reference-implementation values (the historical defaults).
    #[must_use]
    pub fn reference() -> Self {
        Self {
            rho_l_kg_m3: RHO_L_KG_M3,
            mu_s_pa_s: MU_S_PA_S,
            mu_l_pa_s: MU_L_PA_S,
            d_gl_m2_s: DGL_M2_S,
            k_h_pa_m3_mol: KH_PA_M3_MOL,
            c0_mol_m3: C0_MOL_M3,
            xi_m: XI_M,
        }
    }

    /// Plaksin et al. (2014) Supplemental Table SI values, as printed
    /// (`μ_L = 0.7×10⁻³ Pa·s` in the surrounding-medium slot).
    #[must_use]
    pub fn table_si() -> Self {
        Self {
            rho_l_kg_m3: 1028.0,
            mu_s_pa_s: 0.035,
            mu_l_pa_s: 0.7e-3,
            d_gl_m2_s: 3.0e-9,
            k_h_pa_m3_mol: 1.63e5,
            c0_mol_m3: 0.62,
            xi_m: 0.5e-9,
        }
    }

    /// Table SI with the viscosity augmentation of the npj Acoustics
    /// regime paper: `μ_L = 0.27 Pa·s` in the surrounding-medium slot
    /// (fitted once to the Ye et al. thresholds, then corroborated by
    /// Kubankova et al. 2019 microviscosity measurements); `μ_S` and all
    /// transport values remain at their Table SI values.
    #[must_use]
    pub fn viscosity_augmented() -> Self {
        Self {
            mu_l_pa_s: 0.27,
            ..Self::table_si()
        }
    }

    /// Copy with the surrounding-medium viscosity `μ_L` replaced (the
    /// sensitivity-band constructor: the npj Supplementary Note 3 band is
    /// `μ_L ∈ [0.20, 0.35] Pa·s`).
    #[must_use]
    pub fn with_mu_l(self, mu_l_pa_s: f64) -> Self {
        Self { mu_l_pa_s, ..self }
    }

    /// Physical-consistency predicate.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.rho_l_kg_m3 > 0.0
            && self.mu_s_pa_s > 0.0
            && self.mu_l_pa_s > 0.0
            && self.d_gl_m2_s > 0.0
            && self.k_h_pa_m3_mol > 0.0
            && self.c0_mol_m3 > 0.0
            && self.xi_m > 0.0
    }
}

/// Relative lower bound on deflection (critical compression), `Z_min = −0.49·Δ`
/// (PySONIC `rel_Zmin`).
pub const REL_ZMIN: f64 = -0.49;

/// Leaflet surface area `S(Z) = π(a²+Z²)` `m²`.
#[inline]
fn surface(z: f64) -> f64 {
    PI * (A_RADIUS_M * A_RADIUS_M + z * z)
}

/// Quasi-steady total pressure used for seeding (PySONIC `PtotQS`):
/// `P_M + P_g − P₀ − P_ac + P_elec` (no elastic/viscous terms).
fn ptot_qs(z: f64, ng: f64, qm: f64, pac: f64, delta: f64) -> f64 {
    molecular_pressure(z, delta) + gas_pressure(ng, z, delta) - P0_PA - pac
        + electrical_pressure(z, qm)
}

/// Quasi-steady seed deflection: root of [`ptot_qs`] over `[Z_min, a]`
/// (PySONIC `balancedefQS`, by bisection). Falls back to 0 if no sign change.
fn balanced_deflection(ng: f64, qm: f64, pac: f64, delta: f64) -> f64 {
    let zmin = REL_ZMIN * delta;
    let zmax = A_RADIUS_M;
    let f = |z: f64| ptot_qs(z, ng, qm, pac, delta);
    if f(zmin) * f(zmax) > 0.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (zmin, zmax);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if f(lo) * f(mid) <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Leaflet viscous pressure `−12·U·δ₀·μ_S/R² − 4·U·μ_L/|R|` (PySONIC
/// `PVleaflet + PVfluid`), with the viscosities taken from `flow`.
#[inline]
fn viscous_pressure(u: f64, r: f64, flow: &FlowParameters) -> f64 {
    -12.0 * u * DELTA0_M * flow.mu_s_pa_s / (r * r) - 4.0 * u * flow.mu_l_pa_s / r.abs()
}

/// Linear decay rate of the leaflet velocity under the viscous pressure,
/// `λ(Z) = c_v/(ρ_L·|R|)` with `c_v = 12·δ₀·μ_S/R² + 4·μ_L/|R|` `[1/s]`:
/// the `U` equation is `dU/dt = −λU + G` with `G` the non-viscous
/// remainder. The reciprocal `τ_U = 1/λ` is the leaflet-velocity
/// relaxation time — `≈ 1 ns` at `μ_L = 7×10⁻⁴ Pa·s`, `≈ 3 ps` at
/// `μ_L = 0.27 Pa·s`. Zero at the flat membrane (`R → ∞`, where the
/// acceleration itself vanishes).
#[inline]
fn viscous_decay_rate(z: f64, flow: &FlowParameters) -> f64 {
    let r = curvature_radius(z);
    if !r.is_finite() {
        return 0.0;
    }
    let c_v = 12.0 * DELTA0_M * flow.mu_s_pa_s / (r * r) + 4.0 * flow.mu_l_pa_s / r.abs();
    c_v / (flow.rho_l_kg_m3 * r.abs())
}

/// The exponential-integrator functions `φ₁(x) = (eˣ − 1)/x`,
/// `φ₂(x) = (eˣ − 1 − x)/x²`, `φ₃(x) = (eˣ − 1 − x − x²/2)/x³` on the
/// half-line `x ≤ 0` (here `x = −λ·dt`): Taylor series for `|x| < 1/2`
/// (where the closed forms cancel), `expm1`-based closed forms
/// otherwise (no cancellation on this half-line in either branch).
fn phi123(x: f64) -> (f64, f64, f64) {
    if x.abs() < 0.5 {
        let p1 = 1.0 + x * (1.0 / 2.0 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x / 120.0)));
        let p2 = 0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x / 720.0)));
        let p3 = 1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0 + x / 5040.0)));
        (p1, p2, p3)
    } else {
        let e = x.exp_m1();
        (
            e / x,
            (e - x) / (x * x),
            (e - x - 0.5 * x * x) / (x * x * x),
        )
    }
}

/// Gas molar flux `2·S(Z)·D_gl·(C₀ − P_g/k_H)/ξ` [mol/s] (PySONIC `gasFlux`),
/// with the transport coefficients taken from `flow`.
#[inline]
fn gas_flux(z: f64, pg: f64, flow: &FlowParameters) -> f64 {
    2.0 * surface(z) * flow.d_gl_m2_s * (flow.c0_mol_m3 - pg / flow.k_h_pa_m3_mol) / flow.xi_m
}

/// Mechanical state derivative `[dU, dZ, dn_g]` (SI units: m/s², m/s, mol/s).
///
/// `pm` is the area-averaged intermolecular pressure `P_M(Z)` supplied by the
/// caller (an O(1) table lookup during integration; see [`PmTable`]), keeping the
/// hot path free of the per-step quadrature.
#[inline]
fn derivatives(
    u: f64,
    z: f64,
    ng: f64,
    qm: f64,
    pac: f64,
    delta: f64,
    pm: f64,
    flow: &FlowParameters,
) -> (f64, f64, f64) {
    let r = curvature_radius(z);
    let ptot = pm + gas_pressure(ng, z, delta) - P0_PA - pac
        + elastic_pressure(z)
        + viscous_pressure(u, r, flow)
        + electrical_pressure(z, qm);
    // accP + accNL: P_tot/(ρ_L·|R|) − 3U²/(2R).
    let du = if r.is_finite() {
        ptot / (flow.rho_l_kg_m3 * r.abs()) - 1.5 * u * u / r
    } else {
        0.0
    };
    let pg = gas_pressure(ng, z, delta);
    (du, u, gas_flux(z, pg, flow))
}

/// Quasi-steady leaflet velocity: the root `U` of the acceleration balance
/// with `dU/dt = 0`,
///
/// ```text
/// (3·ρ_L·|R|/(2R))·U² + c_v·U − P_other = 0,
/// c_v = 12·δ₀·μ_S/R² + 4·μ_L/|R|   (viscous coefficient),
/// P_other = P_M + P_g − P₀ − P_ac + P_E + P_elec   (non-viscous pressures).
/// ```
///
/// This is the singular-perturbation (overdamped) reduction of the leaflet
/// ODE: the velocity relaxes on `τ_U = ρ_L·|R|/c_v`, which is orders of
/// magnitude shorter than the carrier period across the whole NICE regime
/// (`τ_U ≈ 1 ns` at `μ_L = 7×10⁻⁴ Pa·s`, `≈ 3 ps` at `μ_L = 0.27 Pa·s`,
/// versus `T ≥ 0.34 µs`), so `U` is slaved to the instantaneous pressures.
/// The root is evaluated in the rationalised form
/// `U = 2·P_other/(c_v + √(c_v² + 4α·P_other))`, continuous with the linear
/// limit `U = P_other/c_v`; if the discriminant is negative (a regime the
/// quadratic cannot balance) the nonlinear term is dropped.
#[inline]
fn quasi_steady_velocity(
    z: f64,
    ng: f64,
    qm: f64,
    pac: f64,
    delta: f64,
    pm: f64,
    flow: &FlowParameters,
) -> f64 {
    let r = curvature_radius(z);
    if !r.is_finite() {
        return 0.0;
    }
    let p_other = pm + gas_pressure(ng, z, delta) - P0_PA - pac
        + elastic_pressure(z)
        + electrical_pressure(z, qm);
    let c_v = 12.0 * DELTA0_M * flow.mu_s_pa_s / (r * r) + 4.0 * flow.mu_l_pa_s / r.abs();
    let alpha = 1.5 * flow.rho_l_kg_m3 * r.abs() / r;
    let disc = c_v * c_v + 4.0 * alpha * p_other;
    if disc < 0.0 {
        return p_other / c_v;
    }
    let denom = c_v + disc.sqrt();
    if denom.abs() < f64::MIN_POSITIVE {
        0.0
    } else {
        2.0 * p_other / denom
    }
}

/// Overdamped derivative: `dZ/dt = U_qs(Z, n_g, t)` with `U` eliminated by
/// [`quasi_steady_velocity`]; the gas equation is unchanged. The returned
/// first component carries `U_qs` so the shared RK4 state stays consistent.
#[inline]
fn derivatives_overdamped(
    z: f64,
    ng: f64,
    qm: f64,
    pac: f64,
    delta: f64,
    pm: f64,
    flow: &FlowParameters,
) -> (f64, f64, f64) {
    let u = quasi_steady_velocity(z, ng, qm, pac, delta, pm, flow);
    let pg = gas_pressure(ng, z, delta);
    (u, u, gas_flux(z, pg, flow))
}

/// Precomputed lookup table of the exact area-averaged intermolecular pressure
/// `P_M(Z)` over the *smooth* deflection range, with linear interpolation and an
/// exact-quadrature fallback in the steep steric-wall band and beyond the table.
///
/// `P_M(Z)` (the [`molecular_pressure`] quadrature) depends only on `Z` for a
/// fixed rest gap, so tabulating it turns the per-derivative cost from an
/// `O(N_quad)` integral into an `O(1)` lookup. Linear interpolation is accurate
/// where `P_M` is gentle; the near-wall band (`Z < z_lo`, where `P_M` rises
/// almost vertically) and any excursion past `z_hi` fall back to the exact
/// quadrature — those regions are visited rarely and at tiny step size, so the
/// fallback cost is negligible while preserving stability/accuracy.
struct PmTable {
    z_lo: f64,
    z_hi: f64,
    inv_dz: f64,
    delta: f64,
    values: Vec<f64>,
}

impl PmTable {
    /// Lower edge of the tabulated (smooth) range, set where the inter-leaflet
    /// gap is half the rest gap (`2·z + Δ = Δ/2`); below this the wall is steep.
    fn smooth_lo(delta: f64) -> f64 {
        -0.25 * delta
    }

    /// Build over `[smooth_lo(δ), z_hi]` with `n` samples of the exact quadrature.
    fn new(z_hi: f64, n: usize, delta: f64) -> Self {
        let z_lo = Self::smooth_lo(delta);
        let dz = (z_hi - z_lo) / (n - 1) as f64;
        let values = (0..n)
            .map(|i| molecular_pressure(z_lo + i as f64 * dz, delta))
            .collect();
        Self {
            z_lo,
            z_hi,
            inv_dz: 1.0 / dz,
            delta,
            values,
        }
    }

    /// `P_M(Z)`: interpolated in the smooth range, exact otherwise.
    #[inline]
    fn at(&self, z: f64) -> f64 {
        if !(z > self.z_lo && z < self.z_hi) {
            return molecular_pressure(z, self.delta); // wall band / out of range
        }
        let x = (z - self.z_lo) * self.inv_dz;
        let i = x as usize;
        let frac = x - i as f64;
        self.values[i] * (1.0 - frac) + self.values[i + 1] * frac
    }
}

/// Transient bilayer-sonophore capacitance source: the leaflet deflection `Z(t)`
/// is the steady-state solution of the full Rayleigh–Plesset ODE under the
/// acoustic carrier, mapped to capacitance through the exact curved-dome geometry
/// ([`super::capacitance::bls_capacitance`]). This is the *exact* (inertial) deflection —
/// the acoustic pressure is the input.
#[derive(Debug, Clone)]
pub struct BilayerSonophoreDynamic {
    /// Phase-periodic capacitance cycle (shared SSOT source; holds C_m and
    /// dC_m/dt over one carrier cycle plus the interpolation).
    cycle: PhaseCycle,
    /// Peak leaflet deflection over the steady cycle `m` (the only `Z` datum
    /// retained; the full `Z(t)` array is not stored).
    peak_deflection_m: f64,
    /// Leaflet elastic tension `T(Z) = k_A·(Z/a)²` [N/m] sampled over the
    /// steady cycle on the same phase grid as the capacitance cycle. This is
    /// the mechanical output that gates tension-sensitive (mechanosensitive)
    /// channels in the coupled slice.
    tension_cycle_n_m: Vec<f64>,
    /// Peak leaflet tension over the steady cycle [N/m].
    peak_tension_n_m: f64,
    /// Angular carrier frequency [rad/ms] (phase interpolation of the
    /// tension cycle).
    omega_rad_ms: f64,
    /// Flow parameters the steady cycle was integrated with.
    flow: FlowParameters,
}

/// One step of the full leaflet ODE over `dt` (SI) by exponential time
/// differencing (Cox–Matthews ETD-RK4), using the precomputed `P_M(Z)`
/// table for the molecular pressure.
///
/// The velocity equation is split as `dU/dt = −λU + G`, with the linear
/// viscous decay rate `λ = λ(Z)` frozen at the step-start deflection
/// ([`viscous_decay_rate`]) and `G` the remainder (non-viscous pressures,
/// the nonlinear term, and the within-step drift of `λ` itself). The
/// `−λU` part is propagated exactly through the φ-function weights, so
/// the step is stable and accurate for `λ·dt ≫ 1` — the regime where
/// plain explicit RK4 has no admissible step at all (`λ·dt_min ≈ 50`
/// at `μ_L = 0.27 Pa·s`; kwavers #1736) — and reduces to classic RK4 as
/// `λ·dt → 0`. `Z` and `n_g` carry no linear term (their weights are
/// the classic RK4 ones) but are evaluated at the ETD stage states.
#[inline]
fn rk4_step_etd(
    s: (f64, f64, f64),
    t: f64,
    dt: f64,
    qm0: f64,
    delta: f64,
    pac: &impl Fn(f64) -> f64,
    pm: &PmTable,
    flow: &FlowParameters,
) -> (f64, f64, f64) {
    let (u0, z0, ng0) = s;
    let lam = viscous_decay_rate(z0, flow);
    // Remainder derivative R(state) = (dU/dt + λU, U, dn_g/dt): the full
    // derivative with the frozen linear decay added back on `U`.
    let rem = |u: f64, z: f64, ng: f64, tt: f64| -> (f64, f64, f64) {
        let d = derivatives(u, z, ng, qm0, pac(tt), delta, pm.at(z), flow);
        (d.0 + lam * u, d.1, d.2)
    };
    let h2 = 0.5 * dt;
    let x2 = -lam * h2;
    let e2 = x2.exp();
    let hw2 = h2 * phi123(x2).0; // U half-step weight (h/2)·φ₁(−λh/2)

    let r0 = rem(u0, z0, ng0, t);
    let sa = (e2 * u0 + hw2 * r0.0, z0 + h2 * r0.1, ng0 + h2 * r0.2);
    let ra = rem(sa.0, sa.1, sa.2, t + h2);
    let sb = (e2 * u0 + hw2 * ra.0, z0 + h2 * ra.1, ng0 + h2 * ra.2);
    let rb = rem(sb.0, sb.1, sb.2, t + h2);
    let sc = (
        e2 * sa.0 + hw2 * (2.0 * rb.0 - r0.0),
        sa.1 + h2 * (2.0 * rb.1 - r0.1),
        sa.2 + h2 * (2.0 * rb.2 - r0.2),
    );
    let rc = rem(sc.0, sc.1, sc.2, t + dt);

    let x = -lam * dt;
    let (p1, p2, p3) = phi123(x);
    // Cox–Matthews weights; at λ = 0 they are (1/6, 1/3, 1/6).
    let wa = p1 - 3.0 * p2 + 4.0 * p3;
    let wb = 2.0 * p2 - 4.0 * p3;
    let wc = -p2 + 4.0 * p3;
    (
        x.exp() * u0 + dt * (wa * r0.0 + wb * (ra.0 + rb.0) + wc * rc.0),
        z0 + dt / 6.0 * (r0.1 + 2.0 * ra.1 + 2.0 * rb.1 + rc.1),
        ng0 + dt / 6.0 * (r0.2 + 2.0 * ra.2 + 2.0 * rb.2 + rc.2),
    )
}

/// One classic RK4 step of the mechanical state over `dt` (SI), using the
/// precomputed `P_M(Z)` table for the molecular pressure.
#[inline]
fn rk4_step(
    s: (f64, f64, f64),
    t: f64,
    dt: f64,
    qm0: f64,
    delta: f64,
    pac: &impl Fn(f64) -> f64,
    pm: &PmTable,
    flow: &FlowParameters,
    overdamped: bool,
) -> (f64, f64, f64) {
    if !overdamped {
        return rk4_step_etd(s, t, dt, qm0, delta, pac, pm, flow);
    }
    let (u, z, ng) = s;
    let add = |w: f64, k: &(f64, f64, f64)| (u + w * k.0, z + w * k.1, ng + w * k.2);
    let deriv = |_su: f64, sz: f64, sng: f64, p: f64, pmz: f64| -> (f64, f64, f64) {
        derivatives_overdamped(sz, sng, qm0, p, delta, pmz, flow)
    };
    let k1 = deriv(u, z, ng, pac(t), pm.at(z));
    let s2 = add(0.5 * dt, &k1);
    let k2 = deriv(s2.0, s2.1, s2.2, pac(t + 0.5 * dt), pm.at(s2.1));
    let s3 = add(0.5 * dt, &k2);
    let k3 = deriv(s3.0, s3.1, s3.2, pac(t + 0.5 * dt), pm.at(s3.1));
    let s4 = add(dt, &k3);
    let k4 = deriv(s4.0, s4.1, s4.2, pac(t + dt), pm.at(s4.1));
    (
        u + dt / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0),
        z + dt / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1),
        ng + dt / 6.0 * (k1.2 + 2.0 * k2.2 + 2.0 * k3.2 + k4.2),
    )
}

impl BilayerSonophoreDynamic {
    /// Phase samples used to store the steady cycle (fine enough that the
    /// central-difference `dC_m/dt` resolves the sharp capacitance excursion).
    const N_SAMPLES: usize = 1000;
    /// Carrier cycles integrated to reach the steady oscillation (the slow
    /// gas-rectification drift settles within this span at the validated
    /// amplitudes).
    const N_SETTLE: usize = 30;
    /// Deflection error tolerance for adaptive step control `m`.
    const Z_TOL_M: f64 = 2.0e-13;
    /// Samples in the precomputed exact `P_M(Z)` lookup table.
    const N_PM_TABLE: usize = 8192;
    /// Hard cap on integration steps (settle + record). Far above the nominal
    /// count (~10⁴); a no-hang backstop for pathological stiff regimes.
    /// Exhausting it is a loud failure (see [`Self::build`]), never a
    /// silently truncated cycle.
    const MAX_STEPS: usize = 200_000;
    /// Smallest admissible capacitance swing of a *driven* recorded cycle
    /// `[µF/cm²]`. A driven membrane whose recorded `C_m` does not swing
    /// past this is a degenerate (stepper-failure) cycle, not a physical
    /// result; construction refuses it. Far below any resolved swing
    /// (the validated cycles swing `≳ 1 µF/cm²`).
    const MIN_CYCLE_SWING_UF_CM2: f64 = 1.0e-9;

    /// Construct by integrating the leaflet ODE to its steady cycle under an
    /// acoustic carrier of peak pressure `pressure_amp_pa` `Pa` and frequency
    /// `freq_mhz` `MHz`, with resting charge set by `v_rest_mv` and rest
    /// capacitance `cm0_uf_cm2` [µF/cm²], using the reference
    /// [`FlowParameters`] (PySONIC values).
    ///
    /// Uses adaptive step-doubling ETD-RK4 (the leaflet ODE is stiff near
    /// the steric wall and, at high `μ_L`, in its viscous velocity mode,
    /// so a fixed step is not stable at therapeutic amplitudes).
    #[must_use]
    pub fn new(cm0_uf_cm2: f64, freq_mhz: f64, pressure_amp_pa: f64, v_rest_mv: f64) -> Self {
        Self::with_flow_parameters(
            cm0_uf_cm2,
            freq_mhz,
            pressure_amp_pa,
            v_rest_mv,
            FlowParameters::reference(),
        )
    }

    /// Construct with explicit [`FlowParameters`] — the entry point for the
    /// Table SI parameter set and for the viscosity-augmented NICE model
    /// (`μ_L = 0.27 Pa·s` in the surrounding-medium slot; see
    /// [`FlowParameters::viscosity_augmented`]).
    ///
    /// **Stiffness note:** the full integrator treats the linear viscous
    /// decay of the leaflet velocity exponentially ([`rk4_step_etd`]), so
    /// it covers both viscosity regimes, including `μ_L = 0.27 Pa·s`
    /// (`τ_U ≈ 3 ps`), where the pre-#1736 plain explicit RK4 had no
    /// admissible step and silently recorded a degenerate cycle. If the
    /// step budget is ever exhausted, or a driven cycle records
    /// degenerate, construction panics rather than returning a wrong
    /// source (see [`Self::build`]).
    #[must_use]
    pub fn with_flow_parameters(
        cm0_uf_cm2: f64,
        freq_mhz: f64,
        pressure_amp_pa: f64,
        v_rest_mv: f64,
        flow: FlowParameters,
    ) -> Self {
        Self::build(
            cm0_uf_cm2,
            freq_mhz,
            pressure_amp_pa,
            v_rest_mv,
            flow,
            false,
            Self::MAX_STEPS,
        )
    }

    /// Construct with explicit [`FlowParameters`], integrating the
    /// **overdamped reduction** of the leaflet ODE: the leaflet velocity
    /// is eliminated algebraically (`quasi_steady_velocity`) and only
    /// `(Z, n_g)` are integrated. The reduction is the singular
    /// perturbation of the full ODE for `τ_U ≪ T`, which holds across the
    /// NICE regime (worst case `τ_U/T ≈ 3×10⁻³` at `μ_L = 7×10⁻⁴ Pa·s`,
    /// `≈ 10⁻⁵` at `μ_L = 0.27 Pa·s`), and it removes the stiffness that
    /// makes the explicit full-ODE stepper unusable at the augmented
    /// viscosity.
    ///
    /// **Regime note (measured, not assumed):** the reduction is the
    /// validated production integrator in the augmented regime — at
    /// 0.5 MHz / 500 kPa it produces the full asymmetric capacitance
    /// cycle (`C_m ∈ [0.173, 1.325] µF/cm²`, peak deflection 9.8 nm,
    /// against the full ODE's `[0.165, 1.354]` and 10.5 nm at reference
    /// parameters) and, through the membrane, the Plaksin Fig. 2
    /// post-stimulus AP at 0.35 MHz / 100 kPa. Since the #1736 fix the
    /// full ODE also resolves the augmented regime (its exponential
    /// stepper reproduces this cycle; the two are cross-checked by a
    /// regression test), but the reduction remains the slice's
    /// production path there: it is the singular-perturbation limit the
    /// regime's physics sits in, and it is cheaper. At the reference
    /// viscosity the reduction's own stepper is wall-pinned by stage
    /// overshoot (the reduced `Z` dynamics are stiff there in the
    /// opposite direction), so the full ODE remains the integrator at
    /// reference/Table SI viscosities.
    #[must_use]
    pub fn with_flow_parameters_overdamped(
        cm0_uf_cm2: f64,
        freq_mhz: f64,
        pressure_amp_pa: f64,
        v_rest_mv: f64,
        flow: FlowParameters,
    ) -> Self {
        Self::build(
            cm0_uf_cm2,
            freq_mhz,
            pressure_amp_pa,
            v_rest_mv,
            flow,
            true,
            Self::MAX_STEPS,
        )
    }

    /// Shared construction: integrate to the steady cycle (full ODE or
    /// overdamped reduction) and record one period.
    ///
    /// # Panics
    ///
    /// Panics if the step budget `max_steps` is exhausted before the
    /// settle completes or before the record period is covered, or if a
    /// driven (`pressure_amp_pa > 0`) recorded cycle is degenerate
    /// (capacitance swing below [`Self::MIN_CYCLE_SWING_UF_CM2`]). Both
    /// are stepper failures that must surface loudly: before the
    /// exponential stepper (kwavers #1736) the budget truncation at
    /// `μ_L = 0.27 Pa·s` silently recorded a constant cycle.
    fn build(
        cm0_uf_cm2: f64,
        freq_mhz: f64,
        pressure_amp_pa: f64,
        v_rest_mv: f64,
        flow: FlowParameters,
        overdamped: bool,
        max_steps: usize,
    ) -> Self {
        let f_hz = freq_mhz * 1.0e6;
        let omega_si = 2.0 * PI * f_hz;
        let omega_rad_ms = 2.0 * PI * 1.0e3 * freq_mhz;
        let qm0 = (cm0_uf_cm2 * 1.0e-2) * (v_rest_mv * 1.0e-3); // C/m²
        let delta = rest_gap(qm0);
        let ng0 = initial_gas_mol(delta);
        let zmin = REL_ZMIN * delta;

        let period_s = 1.0 / f_hz;
        let pac = |t: f64| pressure_amp_pa * (omega_si * t).sin();
        let dt_max = period_s / 200.0;
        // Lower bound on the adaptive step — fine enough to resolve the stiff
        // steric wall. The per-step cost is dominated by `P_M`, which is an O(1)
        // table lookup here (see `pm_table`), so a fine `dt_min` is affordable.
        let dt_min = period_s / 5.0e6;

        // Exact `P_M(Z)` precomputed over the deflection range (O(1) lookup in the
        // hot path); rebuilt once per construction. Range spans the steric wall to
        // beyond the largest plausible expansion.
        let pm = PmTable::new(A_RADIUS_M, Self::N_PM_TABLE, delta);

        // Adaptive step-doubling RK4 with an inelastic steric wall. The
        // intermolecular pressure rises near-vertically toward `Z_min`, so an
        // explicit step that reaches the wall overshoots; clamping `Z` to `Z_min`
        // **and zeroing the inward velocity** there (the leaflets cannot
        // interpenetrate) removes the runaway that would otherwise force the
        // stepper to collapse to `dt_min` every cycle. The step is accepted once
        // it meets tolerance or hits `dt_min`; `*dt` then holds the accepted step.
        let advance = |s: (f64, f64, f64), t: f64, dt: &mut f64| -> (f64, f64, f64) {
            loop {
                let full = rk4_step(s, t, *dt, qm0, delta, &pac, &pm, &flow, overdamped);
                let half = rk4_step(s, t, 0.5 * *dt, qm0, delta, &pac, &pm, &flow, overdamped);
                let two = rk4_step(
                    half,
                    t + 0.5 * *dt,
                    0.5 * *dt,
                    qm0,
                    delta,
                    &pac,
                    &pm,
                    &flow,
                    overdamped,
                );
                let err = (two.1 - full.1).abs();
                // Accept once tolerance is met OR the step floor is reached. The
                // `dt_min` branch must accept unconditionally (even on a non-finite
                // step) — otherwise a wall blow-up at the floor cannot shrink
                // further and would loop forever.
                if err <= Self::Z_TOL_M || *dt <= dt_min {
                    let (mut u, mut z, ng) = two;
                    // Hard steric-wall contact (or a blown step at the floor):
                    // stop at the wall, drop the inward velocity, keep prior gas.
                    if !(z.is_finite() && u.is_finite() && ng.is_finite()) {
                        return (0.0, zmin, if ng.is_finite() { ng } else { s.2 });
                    }
                    if z <= zmin {
                        z = zmin;
                        u = u.max(0.0); // inelastic contact: no further inward motion
                    }
                    return (u, z, ng);
                }
                *dt = (0.5 * *dt).max(dt_min);
            }
        };

        // Seed: quasi-steady deflection at the first sub-step (PySONIC).
        let mut s = (
            0.0_f64,
            balanced_deflection(ng0, qm0, pac(dt_max), delta).max(zmin),
            ng0,
        );
        let mut t = 0.0_f64;
        // Each step starts from `dt_max`; `advance` shrinks toward `dt_min` only as
        // the local error requires, so the step size need not be carried.
        let dt = dt_max;

        // Settle to the steady cycle (the slow gas-rectification drift, not just
        // the mechanical peak, must equilibrate). Steps are clamped to land
        // exactly on `settle_end = N·period`, so `t` is at carrier phase 0 for
        // recording. A hard step budget guarantees construction terminates even in
        // a pathological stiff regime — and exhausting it panics (asserted
        // below) rather than recording the truncated cycle.
        let mut steps = 0usize;
        let settle_end = Self::N_SETTLE as f64 * period_s;
        while t < settle_end && steps < max_steps {
            let mut hh = dt.min(settle_end - t);
            s = advance(s, t, &mut hh);
            t += hh;
            steps += 1;
        }
        assert!(
            t >= settle_end,
            "BilayerSonophoreDynamic: step budget ({max_steps}) exhausted at \
             t = {t:.3e} s before the cycle settled ({settle_end:.3e} s); \
             refusing to record a truncated cycle"
        );

        // Record one steady period onto a uniform phase grid (O(steps + n): a
        // single forward grid pointer fills samples as `t` passes them).
        let n = Self::N_SAMPLES;
        let t0 = t;
        let record_end = t + period_s;
        let mut z_cycle = vec![s.1; n];
        let mut prev = (t, s.1);
        let mut gi = 0usize;
        while t < record_end && steps < max_steps {
            let mut hh = dt.min(record_end - t);
            let ns = advance(s, t, &mut hh);
            let cur = (t + hh, ns.1);
            while gi < n {
                let tg = t0 + (gi as f64 / n as f64) * period_s;
                if tg > cur.0 {
                    break;
                }
                let frac = if cur.0 > prev.0 {
                    (tg - prev.0) / (cur.0 - prev.0)
                } else {
                    0.0
                };
                z_cycle[gi] = prev.1 * (1.0 - frac) + cur.1 * frac;
                gi += 1;
            }
            s = ns;
            t += hh;
            prev = cur;
            steps += 1;
        }
        assert!(
            t >= record_end,
            "BilayerSonophoreDynamic: step budget ({max_steps}) exhausted at \
             t = {t:.3e} s before the record period was covered \
             ({record_end:.3e} s); refusing to record a truncated cycle"
        );
        let peak_deflection_m = z_cycle.iter().cloned().fold(f64::MIN, f64::max);
        let cm_cycle: Vec<f64> = z_cycle
            .iter()
            .map(|&zz| bls_capacitance(zz, cm0_uf_cm2, A_RADIUS_M, delta))
            .collect();
        // Non-degenerate-cycle guard: a driven membrane must swing. A
        // constant recorded cycle is the signature of a stepper failure
        // (the #1736 degeneration), never a physical result.
        if pressure_amp_pa > 0.0 {
            let (mut cmin, mut cmax) = (f64::INFINITY, f64::NEG_INFINITY);
            for &c in &cm_cycle {
                cmin = cmin.min(c);
                cmax = cmax.max(c);
            }
            assert!(
                cmax - cmin > Self::MIN_CYCLE_SWING_UF_CM2,
                "BilayerSonophoreDynamic: driven cycle is degenerate (C_m \
                 swing {:.3e} µF/cm² at {pressure_amp_pa:.1} Pa); the \
                 stepper failed to resolve the leaflet dynamics",
                cmax - cmin
            );
        }
        let tension_cycle_n_m: Vec<f64> = z_cycle.iter().map(|&zz| elastic_tension(zz)).collect();
        let peak_tension_n_m = tension_cycle_n_m.iter().cloned().fold(f64::MIN, f64::max);

        Self {
            cycle: PhaseCycle::new(cm0_uf_cm2, omega_rad_ms, cm_cycle),
            peak_deflection_m,
            tension_cycle_n_m,
            peak_tension_n_m,
            omega_rad_ms,
            flow,
        }
    }

    /// Peak leaflet deflection over the steady cycle `m` (validation accessor).
    #[inline]
    #[must_use]
    pub fn peak_deflection_m(&self) -> f64 {
        self.peak_deflection_m
    }

    /// Peak leaflet elastic tension over the steady cycle [N/m].
    #[inline]
    #[must_use]
    pub fn peak_tension_n_m(&self) -> f64 {
        self.peak_tension_n_m
    }

    /// Flow parameters this source's steady cycle was integrated with.
    #[inline]
    #[must_use]
    pub fn flow_parameters(&self) -> FlowParameters {
        self.flow
    }

    /// Leaflet elastic tension `T(Z(t)) = k_A·(Z/a)²` [N/m] at absolute time
    /// `t_ms`, interpolated on the steady cycle by carrier phase (the same
    /// phase convention as the capacitance cycle). This is the mechanical
    /// drive seen by tension-gated (mechanosensitive) channels coupled to
    /// the sonophore.
    #[inline]
    #[must_use]
    pub fn leaflet_tension_n_m(&self, t_ms: f64) -> f64 {
        let arr = &self.tension_cycle_n_m;
        let n = arr.len();
        let phase = (self.omega_rad_ms * t_ms).rem_euclid(2.0 * PI);
        let x = phase / (2.0 * PI) * n as f64;
        let i = (x.floor() as usize) % n;
        let frac = x - x.floor();
        arr[i] * (1.0 - frac) + arr[(i + 1) % n] * frac
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acoustics::therapy::neuromodulation::intramembrane_cavitation::CapacitanceSource;

    /// `(min, max)` of the recorded capacitance cycle over one carrier period.
    fn cm_range(src: &BilayerSonophoreDynamic, freq_mhz: f64) -> (f64, f64) {
        let period_ms = 1.0 / (1.0e3 * freq_mhz);
        let (mut cmin, mut cmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..1000 {
            let c = src.capacitance(period_ms * i as f64 / 1000.0);
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        (cmin, cmax)
    }

    #[test]
    fn full_stepper_resolves_augmented_viscosity_cycle() {
        // Regression guard for kwavers #1736: the full explicit stepper at
        // the fitted mu_L = 0.27 Pa s (tau_U ~ 3 ps, far below the step
        // floor) silently recorded a constant capacitance cycle
        // (C_m = [0.176, 0.176] uF/cm^2) while the overdamped reduction of
        // the same ODE produces the full asymmetric cycle. The full stepper
        // must now reproduce that cycle (cross-checked against the
        // reduction, the regime's validated reference).
        let (cm0, f, p, v_rest) = (1.0, 0.5, 500.0e3, -71.9);
        let flow = FlowParameters::viscosity_augmented();
        let full = BilayerSonophoreDynamic::with_flow_parameters(cm0, f, p, v_rest, flow);
        let od = BilayerSonophoreDynamic::with_flow_parameters_overdamped(cm0, f, p, v_rest, flow);
        let (fmin, fmax) = cm_range(&full, f);
        let (omin, omax) = cm_range(&od, f);
        // The reduction's measured cycle (0.5 MHz / 500 kPa).
        assert!(
            (0.14..=0.21).contains(&omin) && (1.15..=1.45).contains(&omax),
            "overdamped reference cycle drifted: [{omin}, {omax}]"
        );
        // The full stepper must land on the same cycle, not a constant.
        // The peak agreement is looser than the minimum's: the full ODE
        // retains leaflet inertia, which the reduction eliminates by
        // construction (measured gap 0.063 uF/cm^2 on the peak, 4e-5 on
        // the minimum, 0.04% on Z_peak).
        assert!(
            (fmin - omin).abs() <= 0.02 && (fmax - omax).abs() <= 0.08,
            "full stepper cycle [{fmin}, {fmax}] vs overdamped [{omin}, {omax}]"
        );
        let z_full = full.peak_deflection_m();
        let z_od = od.peak_deflection_m();
        assert!(
            (z_full / z_od - 1.0).abs() <= 0.15,
            "peak deflection full {z_full} vs overdamped {z_od}"
        );
    }

    #[test]
    #[should_panic(expected = "step budget")]
    fn step_budget_exhaustion_panics() {
        // Fail-loud truncation (#1736): a construction that cannot finish
        // its settle inside the step budget must panic, not record the
        // truncated cycle. A four-step budget cannot settle 30 cycles.
        let _ = BilayerSonophoreDynamic::build(
            1.0,
            0.5,
            500.0e3,
            -71.9,
            FlowParameters::reference(),
            false,
            4,
        );
    }

    #[test]
    fn full_stepper_control_regime_unchanged() {
        // Control: at the reference viscosity (mu_L = 7e-4 Pa s, where the
        // explicit stepper always behaved) the fix must not move the
        // recorded cycle beyond the stepper's own tolerance scale. Values
        // recorded on the pre-fix tree: C_m in [0.164677, 1.354469]
        // uF/cm^2, Z_peak = 10.447 nm (0.5 MHz / 500 kPa).
        let src = BilayerSonophoreDynamic::new(1.0, 0.5, 500.0e3, -71.9);
        let (cmin, cmax) = cm_range(&src, 0.5);
        assert!((cmin - 0.164677).abs() <= 0.002, "C_m min moved: {cmin}");
        assert!((cmax - 1.354469).abs() <= 0.004, "C_m max moved: {cmax}");
        let z_nm = src.peak_deflection_m() * 1.0e9;
        assert!((z_nm - 10.447).abs() <= 0.1, "Z peak moved: {z_nm} nm");
    }
}

impl CapacitanceSource for BilayerSonophoreDynamic {
    #[inline]
    fn capacitance(&self, t_ms: f64) -> f64 {
        self.cycle.capacitance(t_ms)
    }
    #[inline]
    fn capacitance_rate(&self, t_ms: f64) -> f64 {
        self.cycle.capacitance_rate(t_ms)
    }
    #[inline]
    fn baseline_capacitance(&self) -> f64 {
        self.cycle.baseline_capacitance()
    }
    #[inline]
    fn carrier_omega_rad_ms(&self) -> f64 {
        self.cycle.carrier_omega_rad_ms()
    }
    #[inline]
    fn is_source_valid(&self) -> bool {
        self.cycle.is_source_valid()
    }
}
