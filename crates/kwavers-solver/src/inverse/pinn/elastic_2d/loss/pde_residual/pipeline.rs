//! Elastic-wave PDE residual for `ElasticPINN2D`.
//!
//! Thin adapter over `autodiff_utils::elastic`:
//! `ElasticPINN2D::forward` takes three separate leaf `Var`s `(x, y, t)`,
//! while the shared autodiff utility expects a single `forward_fn(&Var) ->
//! Var` closure over a combined `[batch, 3]` input (columns `[t, x, y]`, the
//! convention used throughout `autodiff_utils`). This module only performs
//! that column-slicing adaptation; the physics and finite-difference
//! numerics live entirely in `autodiff_utils::elastic`.

use coeus_autograd::Var;

use crate::inverse::pinn::elastic_2d::model::ElasticPINN2D;
use crate::inverse::pinn::ml::autodiff_utils::{
    compute_elastic_wave_residual_2d_with_vars, split_columns, stack_columns,
};

/// Elastic-wave PDE residual components `(residual_x, residual_y)`, each `[N, 1]`.
type ElasticResidualPair<B> = (Var<f32, B>, Var<f32, B>);

/// Compute elastic wave equation PDE residual: R = ρ ∂²u/∂t² − ∇·σ
///
/// Where σ is computed from displacement via:
/// - strain: ε = ∇_s u (symmetric gradient)
/// - stress: σ = λ tr(ε) I + 2μ ε (Hooke's law)
///
/// ## Arguments
///
/// * `model` - the network; `forward_fn` re-evaluates it at several
///   perturbed collocation points for the finite-difference second-order
///   terms, so gradient contributions correctly flow back to `model`'s
///   weights (see `autodiff_utils::second_order`'s module-level
///   weight-gradient contract).
/// * `x`, `y`, `t` - Coordinates `[N, 1]` (leaf `Var`s; values only — the
///   combined tensor is rebuilt internally for the FD perturbations)
/// * `rho` - Density (kg/m³)
/// * `lambda` - First Lamé parameter (Pa)
/// * `mu` - Shear modulus (Pa)
///
/// ## Returns
///
/// `(residual_x, residual_y)` — PDE residuals per component `[N, 1]`, live
/// `Var`s safe to square, mean, and `.backward()` as a trained loss term.
/// # Errors
/// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
pub fn compute_elastic_wave_pde_residual<B>(
    model: &ElasticPINN2D<B>,
    x: &Var<f32, B>,
    y: &Var<f32, B>,
    t: &Var<f32, B>,
    rho: f64,
    lambda: f64,
    mu: f64,
) -> Result<ElasticResidualPair<B>, kwavers_core::error::KwaversError>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    let input = stack_columns([t, x, y])?;
    let forward_fn =
        |combined_input: &Var<f32, B>| -> kwavers_core::error::KwaversResult<Var<f32, B>> {
            let [t, x, y] = split_columns::<B, 3>(combined_input)?;
            model.forward(&x, &y, &t)
        };

    compute_elastic_wave_residual_2d_with_vars(
        forward_fn,
        &input,
        (rho, model.rho.as_ref()),
        (lambda, model.lambda.as_ref()),
        (mu, model.mu.as_ref()),
    )
}
