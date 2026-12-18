//! Time-derivative autodiff utilities: ∂u/∂t and ∂²u/∂t².
//!
//! # References
//! - Raissi et al. (2019): "Physics-informed neural networks". *J. Comput. Phys.*, 378, 686–707.

use crate::inverse::pinn::be;
use coeus_autograd::Var;

use super::ForwardOutput;

/// Compute first-order time derivative ∂u/∂t.
///
/// # Arguments
/// - `forward_fn`: Function that performs forward pass through the model.
/// - `input`: Input tensor of shape `[batch, 3]` where columns are `[t, x, y]`.
/// - `output_component`: Which output component to differentiate (0 for u_x, 1 for u_y).
///
/// # Returns
/// Tensor of shape `[batch, 1]` containing ∂u/∂t for the specified component.
///
/// # coeus_autograd pattern
/// ```text
/// input_grad = be(Var::new(input.clone(), true))?
/// output = forward(&input_grad)
/// sum(output_component).backward()
/// du_dt = input_grad.grad()[:, 0]   // column 0 = time
/// ```
/// # Errors
/// - Propagates any [`crate::KwaversError`] returned by called functions.
pub fn compute_time_derivative<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
    output_component: usize,
) -> Result<coeus_tensor::Tensor<f32, B>, kwavers_core::error::KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    let batch = input.shape()[0];
    let input_grad = be(Var::new(input.clone(), true))?;
    let output = forward_fn(&input_grad).into_forward_result()?;
    let component = be(coeus_autograd::slice(
        &output,
        &[(0, batch), (output_component, output_component + 1)],
    ))?;
    be(coeus_autograd::sum(&component))?
        .backward()
        .map_err(|error| {
            kwavers_core::error::KwaversError::InternalError(format!(
                "time derivative backward: {error}"
            ))
        })?;
    let dt_grad = input_grad
        .grad()
        .ok_or_else(|| {
            kwavers_core::error::KwaversError::InternalError(
                "Failed to compute time derivative gradient".into(),
            )
        })?
        .slice(&[(0, batch), (0, 1)])
        .to_contiguous();
    be(dt_grad)
}

/// Compute second-order time derivative ∂²u/∂t² via central finite differences.
///
/// # Arguments
/// - `forward_fn`: Function that performs forward pass through the model.
/// - `input`: Input tensor `[batch, 3]` with columns `[t, x, y]`.
/// - `output_component`: Output component index.
///
/// # Returns
/// `Var` `[batch, 1]` containing ∂²u/∂t², still connected to the network's
/// weight graph (see `second_order`'s weight-gradient contract).
///
/// # Mathematical Note
/// `∂²u/∂t² ≈ (u(t+h) − 2u(t) + u(t−h)) / h²` on the shared central stencil
/// with its non-dimensional step `h = 2⁻⁶`; truncation `O(h²)`.
/// # Errors
/// - Propagates forward and backend errors.
pub fn compute_second_time_derivative<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
    output_component: usize,
) -> Result<Var<f32, B>, kwavers_core::error::KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    let stencil = super::second_order::unit_stencil(forward_fn, input)?;
    super::second_order::output_component(&stencil.second(0)?, output_component)
}
