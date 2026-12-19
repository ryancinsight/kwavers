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
    /// The method's own residual at the returned image. TV and the sweeps
    /// measure different quantities, so the variants are not comparable.
    pub residual: PhotoacousticResidual,
}

/// The stopping quantity of one iterative photoacoustic method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PhotoacousticResidual {
    /// TV model-based: an absolute upper bound on `‖L·(x − T(x))‖₂`, the
    /// Euclidean norm of the proximal-gradient mapping at the returned image
    /// `x` (`T` the exact update, `L` the Lipschitz bound), including the
    /// bounded proximal-solve error and the rounding error of the evaluated
    /// data gradient. Convergence compares it with the solver's absolute
    /// tolerance.
    GradientMappingBound(f64),
    /// SIRT, ART, OSEM: the measured relative step `‖xₖ − xₖ₋₁‖ / ‖xₖ‖` of
    /// the last sweep (zero when both are zero; infinite when no sweep
    /// ran). It is the size of the last update, not a distance to the
    /// fixed point: with a contraction rate `ρ` that distance can be up to
    /// `ρ/(1 − ρ)` times larger. Convergence compares it with `1e-8`.
    RelativeSweepChange(f64),
}

impl PhotoacousticResidual {
    /// The TV gradient-mapping bound, or `None` for a sweep residual.
    #[must_use]
    pub fn gradient_mapping_bound(self) -> Option<f64> {
        match self {
            Self::GradientMappingBound(bound) => Some(bound),
            Self::RelativeSweepChange(_) => None,
        }
    }

    /// The relative change of the last sweep, or `None` for a TV bound.
    #[must_use]
    pub fn relative_sweep_change(self) -> Option<f64> {
        match self {
            Self::RelativeSweepChange(change) => Some(change),
            Self::GradientMappingBound(_) => None,
        }
    }
}
