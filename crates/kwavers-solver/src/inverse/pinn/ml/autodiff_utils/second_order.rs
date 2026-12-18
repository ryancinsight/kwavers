//! Second-order spatial derivatives over `[t, x, y]` inputs: ∂²u/∂xᵢ², ∇²u
//! and ∇(∇·u), all evaluated on the shared [`CentralStencil`].
//!
//! # References
//! - Raissi et al. (2019): "Physics-informed neural networks". *J. Comput. Phys.*, 378, 686–707.
//!
//! ## Weight-gradient contract
//!
//! Every function here returns a **`Var`**, not a plain `Tensor`: each value
//! is built purely from finite-difference arithmetic on top of independent
//! forward passes (`forward_fn(&Var::new(perturbed_input, false))`), never
//! through a `Var::grad()` extraction. `Var::grad()` reads a plain
//! accumulator buffer (`Var`'s `grad: Option<Arc<GradBuffer<T,B>>>` field
//! has no `BackwardNode`/`.creator`), so any value built from it is
//! permanently detached from the network's weight graph — a subsequent
//! `.backward()` on a loss containing that value contributes exactly zero
//! gradient to the weights, silently making a "physics loss" term
//! training-inert. Pure multi-forward-pass FD combination avoids this
//! entirely: each perturbed forward pass shares the *same* weight `Var`
//! leaves (`self.layer.weight`, etc.), so ordinary FD arithmetic (`add`,
//! `sub`, `scalar_mul`) on their outputs preserves a live `.creator` chain
//! back to those weights, verified empirically (coeus-nn diagnostic,
//! since removed): an FD combination of forward passes yields a nonzero
//! weight gradient after `backward()`, while combining a `.grad()`-derived
//! value the same way yields exactly zero.
//!
//! The public functions here keep their non-dimensional step
//! (`SECOND_ORDER_STEP` on every axis); PDE residuals on physical
//! coordinates build a [`CentralStencil::physical`] instead.

use crate::inverse::pinn::be;
use coeus_autograd::Var;
use kwavers_core::error::{KwaversError, KwaversResult};

use super::stencil::{CentralStencil, StencilForward};
use super::{ForwardOutput, SECOND_ORDER_STEP};

/// 2D gradient component pair `(∂/∂x, ∂/∂y)`, each `[batch, 1]`.
pub(super) type GradientPair2D<B> = (Var<f32, B>, Var<f32, B>);

/// Column `component` of a `[batch, n_out]` value, `[batch, 1]`.
pub(super) fn output_component<B>(
    value: &Var<f32, B>,
    component: usize,
) -> KwaversResult<Var<f32, B>>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    let batch = value.tensor.shape()[0];
    be(coeus_autograd::slice(
        value,
        &[(0, batch), (component, component + 1)],
    ))
}

/// The spatial second derivatives `∂²u/∂x²`, `∂²u/∂y²`, `∂²u/∂x∂y` of
/// every output component on a `[t, x, y]` stencil, each `[batch, n_out]`.
pub(super) struct SpatialHessian<B: coeus_ops::BackendOps<f32> + Default> {
    xx: Var<f32, B>,
    yy: Var<f32, B>,
    xy: Var<f32, B>,
}

impl<B> SpatialHessian<B>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
{
    /// Evaluate on the spatial axes 1 (x) and 2 (y) of `stencil`.
    pub(super) fn of<F>(stencil: &CentralStencil<B, F, 3>) -> KwaversResult<Self>
    where
        F: StencilForward<B>,
    {
        Ok(Self {
            xx: stencil.second(1)?,
            yy: stencil.second(2)?,
            xy: stencil.mixed(1, 2)?,
        })
    }

    /// ∇²u of one output component, `[batch, 1]`.
    pub(super) fn laplacian(&self, component: usize) -> KwaversResult<Var<f32, B>> {
        be(coeus_autograd::add(
            &output_component(&self.xx, component)?,
            &output_component(&self.yy, component)?,
        ))
    }

    /// ∇(∇·u) of the displacement `(u_x, u_y)` = output components 0 and 1:
    /// `∂(∇·u)/∂x = ∂²u_x/∂x² + ∂²u_y/∂x∂y`, `∂(∇·u)/∂y = ∂²u_x/∂x∂y + ∂²u_y/∂y²`.
    pub(super) fn gradient_of_divergence(&self) -> KwaversResult<GradientPair2D<B>> {
        let ddiv_dx = be(coeus_autograd::add(
            &output_component(&self.xx, 0)?,
            &output_component(&self.xy, 1)?,
        ))?;
        let ddiv_dy = be(coeus_autograd::add(
            &output_component(&self.xy, 0)?,
            &output_component(&self.yy, 1)?,
        ))?;
        Ok((ddiv_dx, ddiv_dy))
    }
}

/// Stencil with the non-dimensional step on every axis of a `[t, x, y]` input.
pub(super) fn unit_stencil<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
) -> KwaversResult<CentralStencil<B, F, 3>>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    CentralStencil::with_steps(forward_fn, input, [SECOND_ORDER_STEP; 3])
}

/// Compute second-order derivative ∂²u/∂xᵢ² via central finite differences.
///
/// # Arguments
/// - `forward_fn`: Forward pass function.
/// - `input`: Input tensor `[batch, 3]` with columns `[t, x, y]`.
/// - `output_component`: Output component (0 for u_x, 1 for u_y).
/// - `spatial_dim`: Dimension to differentiate twice (1 for x, 2 for y).
///
/// # Returns
/// `Var` `[batch, 1]` containing the second derivative, still connected to
/// the network's weight graph (see module-level weight-gradient contract).
///
/// # Mathematical Note
/// `∂²u/∂xᵢ² ≈ (u(xᵢ+h) − 2u(xᵢ) + u(xᵢ−h)) / h²`, truncation `O(h²)`, with
/// `h = 2⁻⁶`, the power of two below the f32 optimum `1.9e-2`.
/// # Errors
/// - [`KwaversError::InvalidInput`] if `spatial_dim` is not 1 or 2; forward
///   and backend errors otherwise.
pub fn compute_second_derivative_2d<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
    output_component: usize,
    spatial_dim: usize,
) -> Result<Var<f32, B>, KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    if !(1..=2).contains(&spatial_dim) {
        return Err(KwaversError::InvalidInput(format!(
            "spatial_dim must be 1 (x) or 2 (y), got {spatial_dim}"
        )));
    }
    let stencil = unit_stencil(forward_fn, input)?;
    self::output_component(&stencil.second(spatial_dim)?, output_component)
}

/// Compute scalar Laplacian ∇²u = ∂²u/∂x² + ∂²u/∂y².
///
/// # Arguments
/// - `forward_fn`: Forward pass function.
/// - `input`: Input tensor `[batch, 3]` with columns `[t, x, y]`.
/// - `output_component`: Output component.
///
/// # Returns
/// `Var` `[batch, 1]` containing the Laplacian.
/// # Errors
/// - Propagates any [`crate::KwaversError`] returned by called functions.
pub fn compute_laplacian_2d<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
    output_component: usize,
) -> Result<Var<f32, B>, KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    let stencil = unit_stencil(forward_fn, input)?;
    let sum = be(coeus_autograd::add(
        &stencil.second(1)?,
        &stencil.second(2)?,
    ))?;
    self::output_component(&sum, output_component)
}

/// Compute gradient of divergence ∇(∇·u) = [∂(∇·u)/∂x, ∂(∇·u)/∂y] for the P-wave term.
///
/// # Arguments
/// - `forward_fn`: Forward pass function.
/// - `input`: Input tensor `[batch, 3]` with columns `[t, x, y]`; output
///   component 0 is `u_x`, 1 is `u_y`.
///
/// # Returns
/// Tuple `(∂(∇·u)/∂x, ∂(∇·u)/∂y)`.
///
/// # Mathematical Specification
/// ```text
/// ∂(∇·u)/∂x = ∂²u_x/∂x² + ∂²u_y/∂x∂y
/// ∂(∇·u)/∂y = ∂²u_x/∂x∂y + ∂²u_y/∂y²
/// ∂²f/∂x∂y ≈ [f(x+h,y+h) − f(x+h,y−h) − f(x−h,y+h) + f(x−h,y−h)] / (4h²)
/// ```
/// # Errors
/// - Propagates any [`crate::KwaversError`] returned by called functions.
pub fn compute_gradient_of_divergence_2d<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
) -> Result<GradientPair2D<B>, KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    SpatialHessian::of(&unit_stencil(forward_fn, input)?)?.gradient_of_divergence()
}
