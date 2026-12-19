//! One convergence report for every iterative photoacoustic reconstruction
//! (TV model-based, SIRT, ART and OSEM), on Athena's shared [`Termination`].

use athena_core::Termination;

/// How an iterative photoacoustic reconstruction ended, returned beside the
/// image it produced.
///
/// Every solver returns its latest finite image whether it converged, ran
/// out of iterations or stopped making certifiable progress, so a caller
/// that accepts an iteration-limited estimate keeps it. Only
/// [`Termination::converged`] (`InitialResidual` or `Converged`) certifies
/// the image; `MaxIterations` means the budget ran out first and
/// `Stagnated` means the solver could not make or certify further progress
/// in floating point.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotoacousticSolveReport {
    /// Initial stationarity, convergence, budget exhaustion, or stalled or
    /// uncertifiable progress.
    pub termination: Termination,
    /// Accepted outer TV updates, or completed SIRT/ART/OSEM sweeps.
    pub iterations: usize,
    /// Size of the method's fixed-point residual at the returned image.
    ///
    /// - TV: an upper bound on the Euclidean norm of the proximal-gradient
    ///   mapping, including the bounded proximal-solve error and the
    ///   rounding error of the evaluated data gradient. Convergence compares
    ///   it with the solver's absolute tolerance.
    /// - SIRT, ART, OSEM: the measured relative change `‖xₖ − xₖ₋₁‖ / ‖xₖ‖`
    ///   over the last sweep (zero when both are zero; infinite when no sweep
    ///   ran). Convergence compares it with a relative tolerance of `1e-8`.
    pub fixed_point_residual: f64,
}
