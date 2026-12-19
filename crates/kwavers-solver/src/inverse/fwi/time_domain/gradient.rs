//! Gradient processing: smoothing, regularization, near-source mute; the TV,
//! four-direction TV and smoothness priors on the shared kwavers-math grid graph.

use super::FwiProcessor;
use crate::inverse::fwi::time_domain::field_ops::{add_scaled_field, write_negative_product};
use kwavers_core::error::KwaversResult;
use kwavers_math::inverse_problems::{
    add_smoothness_gradient, add_tv_gradient, GridGraph, RegularizationWeight,
};
use leto::Array3;

/// Zero the gradient within `radius` voxels (L2 norm) of every active source voxel.
///
/// ## Theorem (near-source artefact suppression)
///
/// At voxels within `λ/2` of a source, `∂²p/∂t²` is dominated by the second
/// derivative of the source wavelet, not by scattered wave physics.  The
/// cross-correlation produces a gradient 10–100× larger than the physical
/// sensitivity, masking the useful signal and causing the normalized gradient to
/// point in the wrong direction.
///
/// ## Reference
///
/// Virieux & Operto (2009), *Geophysics* 74(6), WCC1–WCC26, §Gradient preconditioner.
pub(super) fn mute_gradient_near_sources(
    gradient: &mut Array3<f64>,
    source_p_mask: &Array3<f64>,
    radius: usize,
) {
    let r_sq = (radius * radius) as f64;
    let [nx, ny, nz] = gradient.shape();
    for ([si, sj, sk], &m) in source_p_mask.indexed_iter() {
        if m > 0.5 {
            let imin = si.saturating_sub(radius);
            let imax = (si + radius + 1).min(nx);
            let jmin = sj.saturating_sub(radius);
            let jmax = (sj + radius + 1).min(ny);
            let kmin = sk.saturating_sub(radius);
            let kmax = (sk + radius + 1).min(nz);
            for i in imin..imax {
                for j in jmin..jmax {
                    for k in kmin..kmax {
                        let dr_sq = ((i as isize - si as isize).pow(2)
                            + (j as isize - sj as isize).pow(2)
                            + (k as isize - sk as isize).pow(2))
                            as f64;
                        if dr_sq <= r_sq {
                            gradient[[i, j, k]] = 0.0;
                        }
                    }
                }
            }
        }
    }
}

impl FwiProcessor {
    /// Calculate interaction between two fields (used for testing gradient kernel).
    #[must_use]
    pub fn calculate_interaction(
        &self,
        forward_field: &Array3<f64>,
        adjoint_field: &Array3<f64>,
    ) -> Array3<f64> {
        let mut gradient = Array3::zeros(forward_field.shape());
        write_negative_product(&mut gradient, forward_field, adjoint_field);
        Self::smooth_gradient(&gradient)
    }

    /// Apply smoothing to gradient to reduce high-frequency artifacts.
    ///
    /// # Algorithm
    ///
    /// **ny ≤ 2 (quasi-2-D):** 3×3 box filter in the x–z plane applied to every
    /// y-slice independently.
    ///
    /// **ny > 2 (full-3-D):** 6-connected stencil with centre weighted 3/9.
    /// Each of the six face-connected neighbours contributes 1/9; centre 3/9.
    ///
    /// # Allocation strategy
    ///
    /// Allocates one `Array3::zeros` instead of `gradient.clone()`. Only the
    /// boundary faces (O(N²) elements) are copied from the input.
    #[must_use]
    pub(super) fn smooth_gradient(gradient: &Array3<f64>) -> Array3<f64> {
        let [nx, ny, nz] = gradient.shape();
        let mut smoothed = Array3::<f64>::zeros((nx, ny, nz));

        smoothed
            .slice_with_mut::<2>(&s![0, .., ..])
            .unwrap()
            .assign(
                &gradient
                    .slice_with::<2>(&s![0, .., ..])
                    .expect("invariant: boundary face slice is valid"),
            );
        smoothed
            .slice_with_mut::<2>(&s![nx - 1, .., ..])
            .unwrap()
            .assign(
                &gradient
                    .slice_with::<2>(&s![nx - 1, .., ..])
                    .expect("invariant: boundary face slice is valid"),
            );
        smoothed
            .slice_with_mut::<2>(&s![.., 0, ..])
            .unwrap()
            .assign(
                &gradient
                    .slice_with::<2>(&s![.., 0, ..])
                    .expect("invariant: boundary face slice is valid"),
            );
        smoothed
            .slice_with_mut::<2>(&s![.., ny - 1, ..])
            .unwrap()
            .assign(
                &gradient
                    .slice_with::<2>(&s![.., ny - 1, ..])
                    .expect("invariant: boundary face slice is valid"),
            );
        smoothed
            .slice_with_mut::<2>(&s![.., .., 0])
            .unwrap()
            .assign(
                &gradient
                    .slice_with::<2>(&s![.., .., 0])
                    .expect("invariant: boundary face slice is valid"),
            );
        smoothed
            .slice_with_mut::<2>(&s![.., .., nz - 1])
            .unwrap()
            .assign(
                &gradient
                    .slice_with::<2>(&s![.., .., nz - 1])
                    .expect("invariant: boundary face slice is valid"),
            );

        if ny <= 2 {
            for i in 1..nx - 1 {
                for j in 0..ny {
                    for k in 1..nz - 1 {
                        smoothed[[i, j, k]] = (gradient[[i - 1, j, k - 1]]
                            + gradient[[i, j, k - 1]]
                            + gradient[[i + 1, j, k - 1]]
                            + gradient[[i - 1, j, k]]
                            + gradient[[i, j, k]]
                            + gradient[[i + 1, j, k]]
                            + gradient[[i - 1, j, k + 1]]
                            + gradient[[i, j, k + 1]]
                            + gradient[[i + 1, j, k + 1]])
                            / 9.0;
                    }
                }
            }
        } else {
            for i in 1..nx - 1 {
                for j in 1..ny - 1 {
                    for k in 1..nz - 1 {
                        smoothed[[i, j, k]] = 3.0f64.mul_add(
                            gradient[[i, j, k]],
                            gradient[[i - 1, j, k]]
                                + gradient[[i + 1, j, k]]
                                + gradient[[i, j - 1, k]]
                                + gradient[[i, j + 1, k]]
                                + gradient[[i, j, k - 1]]
                                + gradient[[i, j, k + 1]],
                        ) / 9.0;
                    }
                }
            }
        }

        smoothed
    }

    /// Apply regularization to gradient.
    ///
    /// `dtv_scale` multiplies the four-direction-TV (FDTV) weight only; it is the
    /// adaptive schedule factor (see [`adaptive_dtv_scale`]). Pass `1.0` for the
    /// constant-weight (non-adaptive) behavior used by every driver except the
    /// steepest-descent [`FwiProcessor::invert`] loop. `frozen` marks voxels
    /// held at known values (a masked inversion's skull): the TV, FDTV and
    /// smoothness priors then couple only free voxels, so none of them pulls
    /// the brain beside the skull toward skull speed (kwavers#1876, #1926).
    /// `spacing` is the grid spacing `[dx, dy, dz]` in metres: a physical
    /// weight differentiates on it, a per-cell weight in grid cells (see
    /// [`crate::inverse::seismic::parameters::RegularizationParameters`]).
    ///
    /// # Errors
    /// Returns [`Err`] if a spacing is not finite and positive or `frozen`
    /// does not have the model's shape.
    pub(super) fn apply_regularization(
        &self,
        gradient: &Array3<f64>,
        model: &Array3<f64>,
        dtv_scale: f64,
        frozen: Option<&Array3<bool>>,
        spacing: [f64; 3],
    ) -> KwaversResult<Array3<f64>> {
        let mut regularized = gradient.clone();
        let reg_params = &self.parameters.regularization;

        if reg_params.tikhonov_weight > 0.0 {
            let w = reg_params.tikhonov_weight;
            add_scaled_field(&mut regularized, model, w);
        }
        let tv = reg_params.tv_weight;
        let dtv = reg_params.directional_tv_weight.scaled(dtv_scale);
        let smoothness = reg_params.smoothness_weight;
        let mut graphs = PriorGraphs::new(model.shape(), spacing, frozen);
        if tv.is_active() {
            add_tv_gradient(
                graphs.get(tv)?,
                regularized.view_mut(),
                model.view(),
                tv.value(),
                TV_EPSILON_SQUARED,
            );
        }
        if dtv.is_active() {
            add_tv_gradient(
                &graphs.get(dtv)?.clone().with_face_diagonals()?,
                regularized.view_mut(),
                model.view(),
                dtv.value(),
                TV_EPSILON_SQUARED,
            );
        }
        if smoothness.is_active() {
            add_smoothness_gradient(
                graphs.get(smoothness)?,
                regularized.view_mut(),
                model.view(),
                smoothness.value(),
            );
        }
        Ok(regularized)
    }
}

/// The FWI prior graphs of one gradient evaluation, built on first use: at
/// most one per unit system ([`RegularizationWeight::PerCell`] on unit
/// spacing, [`RegularizationWeight::Physical`] on the grid's), the second
/// rescaled from the first so the frozen mask is applied once.
struct PriorGraphs<'a> {
    shape: [usize; 3],
    spacing: [f64; 3],
    frozen: Option<&'a Array3<bool>>,
    per_cell: Option<GridGraph<3>>,
    physical: Option<GridGraph<3>>,
}

impl<'a> PriorGraphs<'a> {
    const fn new(shape: [usize; 3], spacing: [f64; 3], frozen: Option<&'a Array3<bool>>) -> Self {
        Self {
            shape,
            spacing,
            frozen,
            per_cell: None,
            physical: None,
        }
    }

    /// The graph in the units of `weight`.
    fn get(&mut self, weight: RegularizationWeight) -> KwaversResult<&GridGraph<3>> {
        let spacing = weight.spacing(self.spacing);
        let (slot, other) = if weight.is_physical() {
            (&mut self.physical, &self.per_cell)
        } else {
            (&mut self.per_cell, &self.physical)
        };
        match slot {
            Some(graph) => Ok(graph),
            None => {
                let graph = match other {
                    Some(graph) => graph.clone().with_spacing(spacing)?,
                    None => regularization_graph(self.shape, spacing, self.frozen)?,
                };
                Ok(slot.insert(graph))
            }
        }
    }
}

/// Floor for the adaptive directional-TV scale.
///
/// The FDTV prior is never fully switched off (retains 10 % of its weight at
/// convergence): a residual edge-preserving regularization keeps the
/// ill-conditioned null-space components of the sparse-aperture problem damped
/// even after the data-fit has stabilized.
pub(in crate::inverse::fwi::time_domain) const DIRECTIONAL_TV_MIN_SCALE: f64 = 0.1;

/// Adaptive directional-TV (FDTV) weight scale for the current iteration.
///
/// Returns `clamp(rel_change / max_change, min_scale, 1.0)`, the FWI analog of
/// the adaptive parameter control of the FDTV+POCS scheme (PMC10745410):
/// `rel_change` is the relative model change observed on the previous step and
/// `max_change` the largest such change seen so far, so the factor is `1.0`
/// while the model is moving fastest (early iterations) and decays toward
/// `min_scale` as the inversion converges — preserving recovered detail near
/// the solution. Returns `1.0` when no change has yet been recorded
/// (`max_change <= 0`), i.e. on the first iteration.
#[must_use]
pub(in crate::inverse::fwi::time_domain) fn adaptive_dtv_scale(
    rel_change: f64,
    max_change: f64,
    min_scale: f64,
) -> f64 {
    if max_change <= 0.0 || !rel_change.is_finite() {
        return 1.0;
    }
    (rel_change / max_change).clamp(min_scale, 1.0)
}

/// Huber smoothing constant ε², in (m/s)² per cell or (m/s per metre)² for
/// a physical weight, shared by the TV and FDTV functionals and their
/// gradients (kwavers-math `tv_energy` /
/// `add_tv_gradient` on one graph, so the gradient is the exact derivative).
pub(in crate::inverse::fwi::time_domain) const TV_EPSILON_SQUARED: f64 = 1e-16;

/// The kwavers-math difference graph behind every FWI prior: the axis
/// stencil with `spacing` (metres, or unit spacing for per-cell weights),
/// minus the edges that touch a
/// `frozen` voxel. The TV and smoothness terms use it as is; the
/// four-direction TV adds its face diagonals, scaled `1/√(h_a² + h_b²)`
/// (Zhang et al. 2023, PMC10745410).
///
/// # Errors
/// Returns `Err` if a spacing is not finite and positive or `frozen` does
/// not have the model's shape.
pub(in crate::inverse::fwi::time_domain) fn regularization_graph(
    shape: [usize; 3],
    spacing: [f64; 3],
    frozen: Option<&Array3<bool>>,
) -> KwaversResult<GridGraph<3>> {
    let graph = GridGraph::new(shape, spacing)?;
    match frozen {
        Some(mask) => graph.with_frozen_view(mask.view()),
        None => Ok(graph),
    }
}
