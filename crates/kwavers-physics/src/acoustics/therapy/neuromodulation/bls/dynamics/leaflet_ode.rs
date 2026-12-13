//! Right-hand side of the leaflet Rayleigh–Plesset ODE (Plaksin et al. 2014,
//! Eq. 2): pressures, gas flux, the full and overdamped state derivatives, and
//! the quasi-static seed deflection.

use super::super::pressures::{
    curvature_radius, elastic_pressure, electrical_pressure, gas_pressure, molecular_pressure,
    A_RADIUS_M, DELTA0_M, P0_PA,
};
use super::FlowParameters;
use std::f64::consts::PI;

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
pub(super) fn balanced_deflection(ng: f64, qm: f64, pac: f64, delta: f64) -> f64 {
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

/// Gas molar flux `2·S(Z)·D_gl·(C₀ − P_g/k_H)/ξ` [mol/s] (PySONIC `gasFlux`),
/// with the transport coefficients taken from `flow`.
#[inline]
fn gas_flux(z: f64, pg: f64, flow: &FlowParameters) -> f64 {
    2.0 * surface(z) * flow.d_gl_m2_s * (flow.c0_mol_m3 - pg / flow.k_h_pa_m3_mol) / flow.xi_m
}

/// Mechanical state derivative `[dU, dZ, dn_g]` (SI units: m/s², m/s, mol/s).
///
/// `pm` is the area-averaged intermolecular pressure `P_M(Z)` supplied by the
/// caller (an O(1) table lookup during integration; see
/// [`PmTable`](super::integrator::PmTable)), keeping the
/// hot path free of the per-step quadrature.
#[inline]
pub(super) fn derivatives(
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
pub(super) fn derivatives_overdamped(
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
