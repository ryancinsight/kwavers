//! The active FWI priors of one iterate, with their energy and gradient.
//!
//! The full time-domain FWI objective is
//!
//! ```text
//! Φ(m) = J(m) + R(m),
//! R(m) = (w_T/2)‖m‖² + w_TV·E_axis(m) + s·w_FDTV·E_diag(m) + w_S·S(m)
//! ```
//!
//! with the data misfit `J`, Tikhonov weight `w_T`, the smoothed TV energy
//! `E` (kwavers-math `tv_energy`; Rudin, Osher & Fatemi 1992, eq. 2.1,
//! smoothed as in Vogel 2002, eq. 8.4) on the axis stencil and on the face
//! diagonals (the four-direction TV, Zhang et al. 2023, PMC10745410), the
//! adaptive FDTV scale `s`, and the first-order smoothness penalty
//! `S(m) = ½ Σ |Dm|²` (kwavers-math `smoothness_energy`). [`Priors`] is the
//! one list of active terms both [`Priors::add_gradient`] (`∇R`, used by
//! every driver's descent direction) and [`Priors::energy`] (`R`, used by
//! every line search) walk, so the line search accepts a step on exactly
//! the objective whose gradient produced it (kwavers#1876 item 3).

use super::gradient::TV_EPSILON;
use super::prior_graphs::Stencil;
use super::FwiProcessor;
use crate::inverse::fwi::time_domain::field_ops::add_scaled_field;
use kwavers_core::error::KwaversResult;
use kwavers_math::inverse_problems::{
    add_smoothness_gradient, add_tv_gradient, smoothness_energy, tv_energy, GridGraph,
    RegularizationWeight,
};
use leto::Array3;
use std::sync::Arc;

/// One active prior term with its weight.
#[derive(Debug, Clone)]
enum PriorTerm {
    /// `(w/2)‖m‖²`, gradient `w·m`.
    Tikhonov(f64),
    /// `w·E(m)` on the graph (axis TV or four-direction TV).
    TotalVariation(Arc<GridGraph<3>>, f64),
    /// `w·S(m) = (w/2) Σ |Dm|²` on the graph.
    Smoothness(Arc<GridGraph<3>>, f64),
}

/// The active priors of one grid, mask, spacing and FDTV scale; see the
/// module docs.
#[derive(Debug, Clone)]
pub(in crate::inverse::fwi::time_domain) struct Priors {
    terms: Vec<PriorTerm>,
}

impl Priors {
    /// Add `∇R(model)` to `gradient`.
    pub(in crate::inverse::fwi::time_domain) fn add_gradient(
        &self,
        gradient: &mut Array3<f64>,
        model: &Array3<f64>,
    ) {
        for term in &self.terms {
            match term {
                PriorTerm::Tikhonov(w) => add_scaled_field(gradient, model, *w),
                PriorTerm::TotalVariation(graph, w) => {
                    add_tv_gradient(&**graph, gradient.view_mut(), model.view(), *w, TV_EPSILON)
                }
                PriorTerm::Smoothness(graph, w) => {
                    add_smoothness_gradient(&**graph, gradient.view_mut(), model.view(), *w);
                }
            }
        }
    }

    /// The prior energy `R(model)`, whose gradient is [`Self::add_gradient`].
    #[must_use]
    #[allow(dead_code, reason = "the line search reads it from the switch-over on")]
    pub(in crate::inverse::fwi::time_domain) fn energy(&self, model: &Array3<f64>) -> f64 {
        self.terms
            .iter()
            .map(|term| match term {
                PriorTerm::Tikhonov(w) => 0.5 * w * model.iter().map(|m| m * m).sum::<f64>(),
                PriorTerm::TotalVariation(graph, w) => {
                    w * tv_energy(&**graph, model.view(), TV_EPSILON)
                }
                PriorTerm::Smoothness(graph, w) => smoothness_energy(&**graph, model.view(), *w),
            })
            .sum()
    }

    /// Whether no prior is active (`R ≡ 0`).
    #[must_use]
    #[allow(dead_code, reason = "the drivers read it from the switch-over on")]
    pub(in crate::inverse::fwi::time_domain) fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }
}

impl FwiProcessor {
    /// The active priors for a model of `shape`.
    ///
    /// `dtv_scale` multiplies the four-direction-TV (FDTV) weight only; it is
    /// the adaptive schedule factor (`adaptive_dtv_scale`). Pass `1.0` for
    /// the constant-weight behavior used by every driver except the
    /// steepest-descent [`FwiProcessor::invert`] loop. `frozen` marks voxels
    /// held at known values (a masked inversion's skull): the TV, FDTV and
    /// smoothness priors then couple only free voxels, so none of them pulls
    /// the brain beside the skull toward skull speed (kwavers#1876, #1926).
    /// `spacing` is the grid spacing `[dx, dy, dz]` in metres: a physical
    /// weight differentiates on it, a per-cell weight in grid cells (see
    /// [`crate::inverse::seismic::parameters::RegularizationParameters`]).
    /// The difference graphs are built on the first call for a grid and mask
    /// and reused by every later one (the processor's prior-graph cache).
    ///
    /// # Errors
    /// Returns [`Err`] if a spacing is not finite and positive or `frozen`
    /// does not have `shape`.
    pub(in crate::inverse::fwi::time_domain) fn priors(
        &self,
        shape: [usize; 3],
        dtv_scale: f64,
        frozen: Option<&Array3<bool>>,
        spacing: [f64; 3],
    ) -> KwaversResult<Priors> {
        let reg = &self.parameters.regularization;
        let graph = |weight: RegularizationWeight, stencil| {
            self.prior_graphs
                .graph(shape, spacing, frozen, weight, stencil)
        };
        let mut terms = Vec::with_capacity(4);
        if reg.tikhonov_weight > 0.0 {
            terms.push(PriorTerm::Tikhonov(reg.tikhonov_weight));
        }
        let tv = reg.tv_weight;
        if tv.is_active() {
            terms.push(PriorTerm::TotalVariation(
                graph(tv, Stencil::Axis)?,
                tv.value(),
            ));
        }
        let dtv = reg.directional_tv_weight.scaled(dtv_scale);
        if dtv.is_active() {
            terms.push(PriorTerm::TotalVariation(
                graph(dtv, Stencil::FaceDiagonals)?,
                dtv.value(),
            ));
        }
        let smoothness = reg.smoothness_weight;
        if smoothness.is_active() {
            terms.push(PriorTerm::Smoothness(
                graph(smoothness, Stencil::Axis)?,
                smoothness.value(),
            ));
        }
        Ok(Priors { terms })
    }
}
