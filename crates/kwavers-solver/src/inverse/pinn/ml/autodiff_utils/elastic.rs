//! Elastic continuum mechanics autodiff utilities: strain tensor and PDE residual.
//!
//! # References
//! - Achenbach, J.D. (1973): *Wave Propagation in Elastic Solids*. North-Holland.
//! - Raissi et al. (2019): "Physics-informed neural networks". *J. Comput. Phys.*, 378, 686–707.

use crate::inverse::pinn::be;
use coeus_autograd::Var;

use kwavers_core::error::KwaversResult;

use super::second_order::{output_component, SpatialHessian};
use super::spatial::compute_spatial_gradient_2d;
use super::stencil::CentralStencil;
use super::ForwardOutput;

/// 2D infinitesimal strain components `(ε_xx, ε_yy, ε_xy)`, each `[batch, 1]`.
///
/// Built from [`compute_spatial_gradient_2d`]'s `Var::grad()`-derived
/// values: these are **detached** from the network's weight graph (see
/// [`super::second_order`]'s module-level weight-gradient contract) — this
/// function is for reporting/monitoring the strain field, not for a loss
/// term that must backprop through the strain computation into weights.
type StrainTensor2D<B> = (
    coeus_tensor::Tensor<f32, B>,
    coeus_tensor::Tensor<f32, B>,
    coeus_tensor::Tensor<f32, B>,
);

/// 2D elastic-wave PDE residual components `(residual_x, residual_y)`, each
/// `[batch, 1]`, still connected to the network's weight graph (see
/// [`super::second_order`]'s module-level weight-gradient contract) — safe
/// to square, mean, and `.backward()` as a trained loss term.
type ElasticResidual2D<B> = (Var<f32, B>, Var<f32, B>);

/// Compute infinitesimal strain tensor ε = ½(∇u + ∇uᵀ) for a 2D displacement field.
///
/// # Arguments
/// - `forward_fn`: Forward pass function.
/// - `input`: Input tensor `[batch, 3]`.
///
/// # Returns
/// Tuple `(ε_xx, ε_yy, ε_xy)`, each of shape `[batch, 1]` — detached values,
/// see the type-level doc on `StrainTensor2D`.
///
/// # Mathematical Note
/// For displacement field u = [u_x, u_y]:
/// ```text
/// ε_xx = ∂u_x/∂x
/// ε_yy = ∂u_y/∂y
/// ε_xy = ½(∂u_x/∂y + ∂u_y/∂x)
/// ```
/// # Errors
/// - Propagates any [`crate::KwaversError`] returned by called functions.
pub fn compute_strain_tensor_2d<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
) -> Result<StrainTensor2D<B>, kwavers_core::error::KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O + Clone,
    O: ForwardOutput<B>,
{
    let (du_x_dx, du_x_dy) = compute_spatial_gradient_2d(forward_fn.clone(), input, 0)?;
    let (du_y_dx, du_y_dy) = compute_spatial_gradient_2d(forward_fn, input, 1)?;

    let epsilon_xx = du_x_dx;
    let epsilon_yy = du_y_dy;
    let epsilon_xy = be(coeus_autograd::scalar_mul(
        &be(coeus_autograd::add(
            &be(Var::new(du_x_dy, false))?,
            &be(Var::new(du_y_dx, false))?,
        ))?,
        0.5,
    ))?
    .tensor;

    Ok((epsilon_xx, epsilon_yy, epsilon_xy))
}

/// Compute the elastic wave equation PDE residual for a 2D domain.
///
/// # Arguments
/// - `forward_fn`: Forward pass function over `[t, x, y]` inputs.
/// - `input`: Input tensor `[batch, 3]` with columns `[t, x, y]`.
/// - `rho`: Mass density ρ (kg/m³).
/// - `lambda`: Lamé first parameter λ (Pa).
/// - `mu`: Shear modulus μ (Pa).
///
/// # Returns
/// Tuple `(residual_x, residual_y)` for each vector component; zero for an
/// exact solution. Both are live `Var`s — see `ElasticResidual2D`.
///
/// # Mathematical Specification
/// Isotropic Navier displacement equation of motion (Achenbach 1973):
/// ```text
/// ρ ∂²u/∂t² = (λ + μ)∇(∇·u) + μ∇²u
/// ```
/// equivalently `(λ + 2μ)∇(∇·u) − μ∇×∇×u`. Using `λ + 2μ` in front of the
/// Laplacian form, as before kwavers #1444, left a residual `μk²u` on an
/// exact P-wave and trained `c_p = √((λ+3μ)/ρ)`. PDE residual:
/// ```text
/// R = ρ ∂²u/∂t² − (λ + μ)∇(∇·u) − μ∇²u
/// ```
/// Derivatives come from one shared central stencil with physical steps:
/// spatial steps from the collocation spread and `h_t = h_x / c_p`, with
/// `c_p = √((λ+2μ)/ρ)` the fastest wave.
/// # Errors
/// - [`crate::KwaversError::InvalidInput`] if `c_p` is not finite and
///   positive or the input is not `[batch, 3]`; forward and backend errors.
pub fn compute_elastic_wave_residual_2d<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
    rho: f64,
    lambda: f64,
    mu: f64,
) -> Result<ElasticResidual2D<B>, kwavers_core::error::KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    compute_elastic_wave_residual_2d_with_vars(
        forward_fn,
        input,
        (rho, None),
        (lambda, None),
        (mu, None),
    )
}

/// Like [`compute_elastic_wave_residual_2d`], but when a material parameter
/// carries an optional trainable `[1]` `Var<f32, B>`, multiplies with
/// `coeus_autograd::mul` so gradients flow through the PDE residual into the
/// inverse material parameters (#1465).
/// # Errors
/// - [`crate::KwaversError::InvalidInput`] if `c_p` is not finite and
///   positive or the input is not `[batch, 3]`; forward and backend errors.
pub fn compute_elastic_wave_residual_2d_with_vars<B, F, O>(
    forward_fn: F,
    input: &coeus_tensor::Tensor<f32, B>,
    rho: (f64, Option<&Var<f32, B>>),
    lambda: (f64, Option<&Var<f32, B>>),
    mu: (f64, Option<&Var<f32, B>>),
) -> Result<ElasticResidual2D<B>, kwavers_core::error::KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    let (rho_val, rho_var) = rho;
    let (lambda_val, lambda_var) = lambda;
    let (mu_val, mu_var) = mu;

    let p_wave_speed = ((lambda_val + 2.0 * mu_val) / rho_val).sqrt();
    let stencil = CentralStencil::<B, _, 3>::physical(forward_fn, input, 0, p_wave_speed)?;

    let second_t = stencil.second(0)?;
    let accel = match rho_var {
        Some(v) => be(coeus_autograd::mul(&second_t, v))?,
        None => be(coeus_autograd::scalar_mul(&second_t, rho_val as f32))?,
    };
    let hessian = SpatialHessian::of(&stencil)?;
    let (d_div_dx, d_div_dy) = hessian.gradient_of_divergence()?;

    let lambda_plus_mu_var = match (lambda_var, mu_var) {
        (Some(lv), Some(mv)) => Some(be(coeus_autograd::add(lv, mv))?),
        (Some(lv), None) => Some(be(coeus_autograd::scalar_add(lv, mu_val as f32))?),
        (None, Some(mv)) => Some(be(coeus_autograd::scalar_add(mv, lambda_val as f32))?),
        (None, None) => None,
    };

    let residual = |component: usize, d_div: &Var<f32, B>| -> KwaversResult<Var<f32, B>> {
        let p_term = match &lambda_plus_mu_var {
            Some(v) => be(coeus_autograd::mul(d_div, v))?,
            None => be(coeus_autograd::scalar_mul(
                d_div,
                (lambda_val + mu_val) as f32,
            ))?,
        };
        let lap = hessian.laplacian(component)?;
        let s_term = match mu_var {
            Some(v) => be(coeus_autograd::mul(&lap, v))?,
            None => be(coeus_autograd::scalar_mul(&lap, mu_val as f32))?,
        };
        let inertia = output_component(&accel, component)?;
        be(coeus_autograd::sub(
            &be(coeus_autograd::sub(&inertia, &p_term))?,
            &s_term,
        ))
    };
    Ok((residual(0, &d_div_dx)?, residual(1, &d_div_dy)?))
}
