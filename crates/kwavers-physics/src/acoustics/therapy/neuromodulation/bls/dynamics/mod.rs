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
mod flow;
mod integrator;
mod leaflet_ode;
mod sonophore;

pub use flow::FlowParameters;
pub use leaflet_ode::REL_ZMIN;
pub use sonophore::BilayerSonophoreDynamic;
