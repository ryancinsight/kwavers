//! Patterned acoustic intensity distribution (PAID) field design.
//!
//! Implements the design framework of Schoen Jr, Gu & Emelianov,
//! "Patterned Acoustic Intensity Distributions Towards In Situ Shear
//! Wave Focusing" (arXiv:2612.23400), kwavers issue #1856: build the
//! array propagation operator, score a target amplitude distribution
//! by attainability and effort, and synthesize the element drives that
//! best realize it.
//!
//! # Formulation (paper section/equation)
//!
//! The harmonic field of a linear array is a linear operator on the
//! per-element complex normal velocities `u` (§2.1, Eqs. 2–3):
//!
//! ```text
//! p = H u,   H_mn = (i/4) H_0^{(1)}(k d_mn),
//! ```
//!
//! with `d_mn` the element-to-field-point distance and each element
//! modelled as `N = 15` sub-elements with matching amplitude and
//! phase. With the SVD `H = U Sigma V^dagger` (Eq. 4), a realizable
//! field is a weighted sum of singular modes `U_n` with accessibility
//! `sigma_n` (Eq. 6). The two design metrics of §2.2 are
//!
//! ```text
//! attainability  eta = 1 - min_{p in span(U)} || |p| - a_t ||^2 / ||a_t||^2   (Eq. 9)
//! effort         E   = sum_n |U_n^dagger p_target|^2 / sigma_n^2             (Eq. 10)
//! ```
//!
//! `eta = 1` marks an exactly achievable amplitude distribution; `E`
//! penalizes reliance on weakly coupled modes and is a relative
//! efficiency measure, not a power in watts. Drive synthesis is the
//! paper's two-step procedure (§3.1, Supp. S-1): a focal-superposition
//! initial guess `u_0`, refined by the regularized alternating-phase
//! least squares of Algorithm 1 (Eqs. S-1.6–S-1.10) with the
//! parameters of Table S-1.1.
//!
//! # Validity regime
//!
//! The formulation holds — and this implementation is valid — only
//! inside the paper's stated assumptions:
//!
//! - **2D propagation in a lossless, homogeneous medium** governed by
//!   the Helmholtz equation (§2.1). Heterogeneous or attenuating
//!   media degrade the operator and both metrics (§5 of the paper).
//! - **Linear acoustics.** The design operator is the linear Green's
//!   function; nonlinear propagation (the paper's simulations use
//!   `B/A = 6`) is not part of the design model.
//! - **Single-frequency (harmonic) design.** Broadband drives are
//!   designed per frequency component and coherently summed (§3.1.2),
//!   which the paper justifies when the pulse duration satisfies
//!   `T >> 1 / max(omega_n)`; this slice implements one component.
//! - **Amplitude-only targets.** The target phase is arbitrary because
//!   the push is harmonic and `I ~ |p|^2`; the associated
//!   plane-wave intensity approximation `I ~= |p|^2 / (2 rho c)`
//!   requires small steering angles (the paper's footnote 2: for the
//!   L7-4, `theta_max ~ 0.15 rad`).
//! - **The design target is the acoustic field, not the shear field**
//!   (§5), and the design space does not account for viscosity.
//!   Coupling a designed force field into an elastic solver is a
//!   separate slice, not part of this module.
//! - Field points must lie off the aperture: the 2D Green's function
//!   is singular at zero element distance.
//!
//! # Scope of this slice
//!
//! Operator construction, the `eta`/`E` metrics, and drive synthesis
//! for one frequency component. Not included: multi-frequency
//! superposition, skeletonization-based centerline extraction (the
//! focal-superposition initializer takes the target centerline as an
//! input), shear-wave coupling, and any contrast (CNR) evaluation.

pub mod kernel;
pub mod metrics;
pub mod operator;
pub mod synthesis;

pub use metrics::{
    attainability, attainability_field, effort, effort_amplitude, PaidSpectrum,
    SINGULAR_VALUE_FLOOR,
};
pub use operator::{
    element_response, PaidArraySpec, PaidFieldGrid, PropagationOperator, PAPER_SUB_ELEMENTS,
};
pub use synthesis::{
    focal_superposition_initial_guess, synthesize_paid, PaidDesign, PaidParameters,
};
