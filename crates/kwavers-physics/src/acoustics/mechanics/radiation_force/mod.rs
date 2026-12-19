//! Finite-$ka$ acoustic radiation force and torque on a sphere in an
//! arbitrary incident beam, by the partial-wave / beam-shape-coefficient
//! (BSC) method (Sapozhnikov & Bailey 2013; Silva 2011; Baresch,
//! Thomas & Marchiano 2013).
//!
//! This module closes the gap recorded in the steered-vortex capability
//! audit: the only sphere-force model previously in the crate was the
//! Rayleigh-limit Gor'kov form (see
//! [`crate::analytical::sonogenetics`]), which requires $ka \ll 1$,
//! while the published vortex-trap regime sits at $ka \approx 6.3$.
//! Here the incident field — analytic or sampled from a simulated phasor
//! field — is expanded about the sphere centre into beam-shape
//! coefficients, the sphere's partial-wave scattering coefficients are
//! applied (rigid, pressure-release, fluid, and elastic sphere models),
//! and the time-averaged force follows from the far-field Brillouin
//! stress tensor in closed series form. The axial torque for vortex
//! beams comes from the same coefficients.
//!
//! ## Validity regime
//!
//! - The sphere is centred at the expansion origin; the incident field
//!   must be source-free in a neighbourhood of the sphere (true of any
//!   beam sampled away from its sources).
//! - The host is an ideal (lossless, inviscid) fluid; viscosity and
//!   acoustic streaming forces are outside this model.
//! - Elastic spheres are lossless isotropic solids; absorbing elastic
//!   materials are not modelled (use an absorbing fluid sphere for a
//!   lossy particle, or extend the model).
//! - Partial waves are truncated at the BSC degree supplied; the
//!   recommended rule is [`scattering::recommended_n_max`], and every
//!   result carries a truncation estimate.
//! - Only the axial ($z$) torque component is evaluated — the
//!   benchmarked quantity for on-axis vortex beams. Transverse torque
//!   components are not supported.
//!
//! ## Benchmarks (all pinned by tests)
//!
//! | Benchmark | Source | Agreement |
//! |---|---|---|
//! | $Y_p$, rigid sphere, $ka = 0.5 \dots 10$ | Hasegawa–Yosioka curve class; independent Brillouin-stress integration | within $2\times10^{-3}$ of reference values; stress-integration cross-check agrees to all printed digits at $ka = 1, 3$ |
//! | $Y_p \to \frac{11}{9}(ka)^4$ | King (1934) | $1.2219$ vs $11/9 = 1.2222$ at $ka = 0.02$ |
//! | $Y_p$, steel sphere in water | Faran/Hickling elastic scattering; stress-integration cross-check | within $2\times10^{-3}$ at $ka = 1, 3, 5, 10$ |
//! | Standing-wave force at $ka = 0.05$ | Gor'kov closed form (crate) | relative difference $1.3$–$1.4\times10^{-3}$, the expected $O((ka)^2)$ finite-size correction |
//! | Vortex torque, absorbing sphere | Zhang & Marston (2011): $T_z = m P_{\mathrm{abs}}/\omega$ | identity holds to $10^{-9}$ relative in code; magnitude/sign verified against direct angular-momentum flux integration ($\sim 10^{-13}$) in the reference prototype; sign flips with topological charge; exactly zero for a lossless sphere |
//! | Scattering coefficients | unitarity $\lvert 1 + 2S_n\rvert = 1$; invisible-sphere identity | machine precision ($\lesssim 10^{-9}$ worst case over models and $ka$) |
//!
//! Digitised point-by-point overlays against the printed $Y_p$ figure
//! curves were **not** used: the reachable sources carry the curves as
//! figures without data tables. The anchors above are the published
//! analytic limits, the identities the published theory requires, and
//! an independent stress-tensor integration of the same partial waves.

pub mod beam;
pub mod force;
pub mod scattering;
pub mod special;

pub use beam::BeamShapeCoefficients;
pub use force::{radiation_force, RadiationForceResult};
pub use scattering::{recommended_n_max, scattering_coefficients, HostMedium, SphereModel};

use kwavers_math::fft::Complex64;

/// Errors returned by the radiation-force API: parameter and regime
/// guards, in the style of the cavitation threshold module.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RadiationForceError {
    /// A scalar parameter that must be positive and finite was not.
    #[error("{name} must be positive and finite, got {value}")]
    NonPositiveParameter {
        /// Name of the offending parameter.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// A fluid-sphere sound speed with non-positive real part or a
    /// positive imaginary part (gain under $e^{-i\omega t}$).
    #[error("fluid sound speed must be finite with positive real part and non-positive imaginary part (absorption), got {value}")]
    InvalidComplexSpeed {
        /// The rejected value.
        value: Complex64,
    },
    /// An elastic pair $(c_L, c_T)$ with $c_L^2 \le \frac43 c_T^2$ has a
    /// non-positive bulk modulus and is not a physical elastic solid.
    #[error("elastic speeds give a non-positive bulk modulus: c_L = {longitudinal_speed}, c_T = {shear_speed}")]
    NonPositiveBulkModulus {
        /// Longitudinal speed [m/s].
        longitudinal_speed: f64,
        /// Shear speed [m/s].
        shear_speed: f64,
    },
    /// An input or intermediate quantity is outside the finite range.
    #[error("nonfinite {quantity} in radiation-force calculation")]
    NonFinite {
        /// Quantity that could not be represented.
        quantity: &'static str,
    },
    /// The projection quadrature cannot resolve the requested degrees.
    #[error("quadrature too coarse for n_max = {n_max}: n_theta = {n_theta}, n_phi = {n_phi} (both must exceed 2 n_max + 1)")]
    QuadratureTooCoarse {
        /// Requested partial-wave degree.
        n_max: usize,
        /// Gauss–Legendre nodes supplied.
        n_theta: usize,
        /// Azimuthal nodes supplied.
        n_phi: usize,
    },
    /// A retained $j_n(kR)$ vanishes at the sampling radius, so the
    /// spherical-harmonic projection is singular there; move the radius.
    #[error("projection singular at degree n = {n}: j_n(kR) ~ 0 for kR = {kr}")]
    ProjectionSingular {
        /// Degree at which the projection fails.
        n: usize,
        /// The dimensionless sampling radius.
        kr: f64,
    },
    /// leto-ops could not build the Gauss–Legendre rule of the projection.
    #[error("Gauss–Legendre rule: {reason}")]
    QuadratureRule {
        /// leto-ops' reason.
        reason: String,
    },
}

#[cfg(test)]
mod regressions;
