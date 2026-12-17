//! One constructor, propagation and plugin CFL contract.
//!
//! # Spatial operator limits
//!
//! - **Finite-difference stencil.** Von Neumann analysis of the explicit
//!   leapfrog gives `dt ≤ L / c` with the Courant length
//!   `L = cfl_limit(order, dimension) · min(active spacing)`
//!   (Taflove & Hagness 2005, §4.7). Singleton axes carry no modes, so they
//!   take no part in the dimension or the spacing (#1358).
//! - **κ-corrected spectral operator.** The k-space path differentiates
//!   spectrally and multiplies both the gradient and the divergence by
//!   `κ = sinc(c_ref·dt·|k|/2)` (Treeby & Cox 2010, J. Biomed. Opt. 15(2)
//!   021314, Eq. 11). A mode then advances with
//!   `ω·dt = 2·(c/c_ref)·sin(c_ref·dt·|k|/2)`, which stays at or below the
//!   leapfrog edge `ω·dt = 2` for every `dt` where `c ≤ c_ref`, and otherwise
//!   requires `dt ≤ 2/(c_ref·k_max)·asin(c_ref/c)`: the bound k-Wave's
//!   `checkStability.m` applies, with `k_max` the largest `|k|` on the grid.
//!   The stencil limit of the configured order says nothing about this
//!   operator; it admitted unstable steps whenever `c_max > c_ref`.
//!
//! # Fixed timestep
//!
//! Every timestep-dependent quantity is built once at construction: the
//! spectral phase factors `κ`, the k-Wave source scalings `2·c·dt/dx`, the
//! relaxation-absorption update factors and the dynamic-source clock
//! `t = n·dt`. A later step with another `dt` would combine coefficients built
//! for two different steps and restart the source clock on the new step
//! (#1762), so the contract refuses any `dt` other than the initialized one,
//! for every temporal scheme, before fields, sources or sensors are touched.

use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_math::fft::wavenumber_vec_positive_nyquist;

use crate::forward::fdtd::config::{FdtdConfig, TemporalScheme};

/// Admission cap for Yoshida-4: the magnitude of its signed central sub-step,
/// `|w0| = 2^(1/3) / (2 − 2^(1/3))` (Yoshida 1990, Phys. Lett. A 150, 262).
///
/// Dividing the leapfrog limit by `|w0|` keeps every sub-step inside the
/// leapfrog edge, i.e. admits `ω·dt ≤ 2/|w0| = 1.174 80`. That is a cap, not
/// the composition's stability edge: the spectral radius of the three-stage
/// propagator for `x'' = −ω²x` stays at one up to `ω·dt = 1.573 40`
/// (bisection; pinned by `yoshida4_cap_lies_inside_the_composition_edge`), so
/// steps between 0.587× and 0.787× of the leapfrog limit are stable but
/// refused.
pub(super) const YOSHIDA4_CFL_DIVISOR: f64 = 1.702_414_383_919_315_3;

/// The spatial operator's own Courant bound, before the temporal scheme.
#[derive(Debug, Clone, Copy)]
pub(super) enum SpatialLimit {
    /// Finite-difference stencil: `dt ≤ courant_length / c`.
    Stencil { courant_length: f64 },
    /// κ-corrected spectral operator with reference speed `c_ref` and the
    /// largest grid wavenumber `k_max`.
    KSpace {
        reference_speed: f64,
        max_wavenumber: f64,
    },
}

impl SpatialLimit {
    /// Stencil limit over the grid's active axes (those longer than one cell).
    pub(super) fn stencil(cfl_limit: f64, grid: &Grid) -> Self {
        let active_spacing = [(grid.nx, grid.dx), (grid.ny, grid.dy), (grid.nz, grid.dz)]
            .into_iter()
            .filter(|&(n, _)| n > 1)
            .map(|(_, spacing)| spacing)
            .fold(f64::INFINITY, f64::min);
        // A grid with no active axis carries no waves; any spacing serves.
        let spacing = if active_spacing.is_finite() {
            active_spacing
        } else {
            grid.dx.min(grid.dy).min(grid.dz)
        };
        Self::Stencil {
            courant_length: cfl_limit * spacing,
        }
    }

    /// k-space limit for reference speed `reference_speed` on `grid`.
    ///
    /// `k_max` is the norm of the per-axis largest wavenumbers in the
    /// positive-Nyquist convention that `generate_kappa` builds `κ` from; a
    /// singleton axis contributes only `k = 0`.
    pub(super) fn kspace(reference_speed: f64, grid: &Grid) -> Self {
        let max_wavenumber = [(grid.nx, grid.dx), (grid.ny, grid.dy), (grid.nz, grid.dz)]
            .into_iter()
            .map(|(n, d)| {
                let k = wavenumber_vec_positive_nyquist(n, d)
                    .into_iter()
                    .fold(0.0_f64, |m, k| m.max(k.abs()));
                k * k
            })
            .sum::<f64>()
            .sqrt();
        Self::KSpace {
            reference_speed,
            max_wavenumber,
        }
    }

    fn limit(self, speed: f64) -> f64 {
        match self {
            Self::Stencil { courant_length } => courant_length / speed,
            Self::KSpace {
                reference_speed,
                max_wavenumber,
            } => {
                if speed <= reference_speed || max_wavenumber == 0.0 {
                    f64::INFINITY
                } else {
                    2.0 / (reference_speed * max_wavenumber) * (reference_speed / speed).asin()
                }
            }
        }
    }
}

/// Reference speed `c_ref` of the κ-corrected operator: the mean of `c0`
/// (the PSTD convention), kept inside `[c_min, c_max]`.
///
/// The k-space bound switches from `+∞` to `2/(c_ref·k_max)·asin(c_ref/c_max)`
/// as soon as `c_max > c_ref`, and at `c_max = c_ref(1 + ε)` the asin branch
/// is the stencil value `π/(c·k_max)`. A plain f64 mean of equal cells can
/// land an ulp on either side of `c` depending on the cell count (1482.3 m/s:
/// above on 8³, below on 16³ and 32³), which flipped a uniform medium's
/// verdict between "any step" and `ν = 1/√3`. The exact mean lies in
/// `[c_min, c_max]`, so clamping removes only rounding: a uniform medium gets
/// `c_ref = c` exactly, and the gate and the κ operators built from this one
/// value agree on it.
pub(super) fn kspace_reference_speed<'a>(c0: impl ExactSizeIterator<Item = &'a f64>) -> f64 {
    let count = c0.len();
    let (sum, c_min, c_max) = c0.fold(
        (0.0_f64, f64::INFINITY, f64::NEG_INFINITY),
        |(sum, lo, hi), &c| (sum + c, lo.min(c), hi.max(c)),
    );
    // `max`/`min` rather than `clamp`, which panics on an empty field.
    (sum / count as f64).max(c_min).min(c_max)
}

#[derive(Debug)]
pub(super) struct TimeStepContract {
    spatial: SpatialLimit,
    max_speed: f64,
    scheme: TemporalScheme,
    staggered: bool,
    initial_dt: f64,
}

impl TimeStepContract {
    pub(super) fn new(config: &FdtdConfig, spatial: SpatialLimit, max_speed: f64) -> Self {
        Self {
            spatial,
            max_speed,
            scheme: config.temporal_scheme,
            staggered: config.staggered_grid,
            initial_dt: config.dt,
        }
    }

    pub(super) fn sampled_max_speed(&self) -> f64 {
        self.max_speed
    }

    pub(super) fn limit(&self, speed: f64) -> f64 {
        let spatial_limit = self.spatial.limit(speed);
        if self.scheme == TemporalScheme::Yoshida4 {
            spatial_limit / YOSHIDA4_CFL_DIVISOR
        } else {
            spatial_limit
        }
    }

    pub(super) fn validate(&self, config: &FdtdConfig, dt: f64) -> KwaversResult<()> {
        let invalid = |parameter: &str, value: String, constraint: String| {
            KwaversError::Config(ConfigError::InvalidValue {
                parameter: parameter.to_owned(),
                value,
                constraint,
            })
        };
        if !dt.is_finite() || dt <= 0.0 {
            return Err(invalid(
                "dt",
                dt.to_string(),
                "time step must be positive and finite".into(),
            ));
        }
        if config.temporal_scheme != self.scheme || config.staggered_grid != self.staggered {
            return Err(invalid(
                "temporal_scheme/staggered_grid",
                format!("{:?}/{}", config.temporal_scheme, config.staggered_grid),
                "construct a new solver to change the initialized field time levels".into(),
            ));
        }
        if dt.to_bits() != self.initial_dt.to_bits() {
            return Err(invalid(
                "dt",
                dt.to_string(),
                format!(
                    "phase factors, source scaling, absorption and the source clock were \
                     built for dt = {:e} s; construct a new solver to change it",
                    self.initial_dt
                ),
            ));
        }
        // The CFL gate proper. `dt` equals `initial_dt` here, so this can only
        // refuse during construction (the first `validate`); a step admitted
        // there passes it on every later call from `step_forward` and the
        // plugin, which add their own cfl_factor-scaled check.
        if self.max_speed.is_finite() && self.max_speed > 0.0 {
            let limit = self.limit(self.max_speed);
            if dt > limit {
                return Err(invalid(
                    "dt",
                    dt.to_string(),
                    format!(
                        "time step exceeds the CFL stability limit dt_max = {limit:.6e} s ({:?})",
                        self.scheme
                    ),
                ));
            }
        }
        Ok(())
    }
}
