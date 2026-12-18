//! Physics computation for 1D Wave Equation PINN using Automatic Differentiation
//!
//! This module implements the core physics-informed learning components for the 1D acoustic
//! wave equation. It uses Coeus automatic differentiation to compute exact derivatives
//! through the PDE residual, enabling true physics-informed neural network training.
//!
//! ## Mathematical Foundation
//!
//! ### 1D Acoustic Wave Equation
//!
//! **Theorem (d'Alembert 1747, Euler 1744)**: The 1D acoustic wave equation describes
//! propagation of pressure/displacement disturbances in compressible fluids:
//!
//! **∂²u/∂t² = c²∂²u/∂x²**
//!
//! Where:
//! - u(x,t): Acoustic pressure or displacement field [Pa or m]
//! - c: Speed of sound in the medium (m/s)
//! - x: Spatial coordinate (m)
//! - t: Time coordinate (s)
//!
//! **Derivation**: From conservation of mass (∂ρ/∂t + ∇·(ρv) = 0) and momentum
//! (ρ∂v/∂t + ∇p = 0) with linearization assumptions (small perturbations, p = c²ρ).
//!
//! **Well-Posedness**: Requires initial conditions u(x,0) = f(x), ∂u/∂t(x,0) = g(x)
//! and boundary conditions (Dirichlet u = u₀ or Neumann ∂u/∂n = 0).
//!
//! ### Physics-Informed Loss Function
//!
//! **L_total = λ_data × L_data + λ_pde × L_pde + λ_bc × L_bc**
//!
//! Where:
//! - **L_data**: Mean squared error between predictions and training data
//!   - L_data = (1/N) Σᵢ (u_pred(xᵢ,tᵢ) - u_data(xᵢ,tᵢ))²
//!   - Enforces data fidelity constraint
//!
//! - **L_pde**: Mean squared error of PDE residual at collocation points
//!   - L_pde = (1/M) Σⱼ (∂²u/∂t² - c²∂²u/∂x²)² / c⁴, the residual in units of ∂²u/∂x²
//!   - Enforces wave equation physics constraint
//!
//! - **L_bc**: Mean squared error of boundary condition violations
//!   - L_bc = (1/K) Σₖ (u_pred(x_bc,t_bc) - u_bc)²
//!   - Enforces boundary constraints (Dirichlet or Neumann)
//!
//! **Loss Weighting Strategy**:
//! - λ_data: Weight for data fidelity (typical: 1.0)
//! - λ_pde: Weight for physics constraint (typical: 1.0-10.0)
//! - λ_bc: Weight for boundary enforcement (typical: 10.0-100.0)
//!
//! ### Second Derivatives
//!
//! `coeus_autograd` has no double backward: one `backward()` on a
//! `requires_grad` input yields a *first* derivative, as a tensor detached
//! from the weights. ∂²u/∂x² and ∂²u/∂t² therefore come from the shared
//! central stencil (`autodiff_utils::CentralStencil`) over forward passes,
//! which keeps the residual on the weight graph. Steps are physical: `h_x`
//! from the spread of the collocation batch and `h_t = h_x / c`.
//!
//! ### Energy Conservation Validation
//!
//! **Theorem**: Solutions to the wave equation satisfy energy conservation:
//!
//! **E(t) = ∫ [(∂u/∂t)² + c²(∂u/∂x)²] dx = constant**
//!
//! This provides a mathematical validation criterion for trained PINNs.
//!
//! ## References
//!
//! 1. **Raissi et al. (2019)**: "Physics-informed neural networks: A deep learning framework
//!    for solving forward and inverse problems involving nonlinear partial differential equations"
//!    Journal of Computational Physics, 378:686-707. DOI: 10.1016/j.jcp.2018.10.045
//!
//! 2. **d'Alembert (1747)**: "Recherches sur la courbe que forme une corde tenduë mise en vibration"
//!    Original derivation of 1D wave equation.
//!
//! 3. **Euler (1744)**: Foundation of wave mechanics from conservation laws.
//!
//! 4. **Griewank & Walther (2008)**: "Evaluating Derivatives: Principles and Techniques
//!    of Algorithmic Differentiation" - SIAM. Theory of automatic differentiation.
//!
//! ## Examples
//!
//! ```rust,ignore
//! use coeus_autograd::Var;
//!
//! type Backend = coeus_core::MoiraiBackend;
//! let backend = Backend::default();
//!
//! let config = PinnConfig::default();
//! let pinn = PinnWave1D::<Backend>::new(config)?;
//!
//! // Collocation points for PDE residual (leaf `Var`s over `[N, 1]` tensors)
//! let x_colloc = be(Var::new(
//!     coeus_tensor::Tensor::from_slice_on(vec![3, 1], &[0.5, 0.6, 0.7], &backend),
//!     false,
//! ))?;
//! let t_colloc = be(Var::new(
//!     coeus_tensor::Tensor::from_slice_on(vec![3, 1], &[0.1, 0.2, 0.3], &backend),
//!     false,
//! ))?;
//!
//! // Compute PDE residual
//! let residual = pinn.compute_pde_residual(&x_colloc, &t_colloc, 343.0);
//!
//! // PDE loss: enforce wave equation
//! let pde_loss = be(coeus_autograd::mean(&coeus_autograd::mul(&residual, &residual)))?;
//! ```

use crate::inverse::pinn::be;
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;

use super::{config::LossWeights, network::PinnWave1D};
use crate::inverse::pinn::ml::autodiff_utils::{split_columns, stack_columns, CentralStencil};

#[cfg(test)]
mod tests;

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PinnWave1D<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Compute the PDE residual `r = ∂²u/∂t² − c²∂²u/∂x²` of the 1D wave
    /// equation (d'Alembert 1747) at the collocation points.
    ///
    /// Both second derivatives come from one central stencil over forward
    /// passes (`autodiff_utils::CentralStencil`) with `h_x = 1.9e-2·L_x`,
    /// `L_x` the spread of `x`, and `h_t = h_x / c`. The residual stays on the
    /// network's weight graph, so `pde_loss` back-propagates, and computing
    /// it accumulates no gradient. Before kwavers #1445 one `backward()` per
    /// "second" derivative gave `u_t − c²u_x`, detached from the weights.
    ///
    /// # Arguments
    ///
    /// * `x` - Spatial coordinates [batch_size, 1] in meters
    /// * `t` - Time coordinates [batch_size, 1] in seconds
    /// * `wave_speed` - Speed of sound c (m/s), typically 343 m/s for air at 20°C
    ///
    /// # Returns
    ///
    /// PDE residual values r(x,t) [batch_size, 1]; zero for an exact solution
    /// up to the stencil's `O(h²)` truncation.
    ///
    /// # Errors
    ///
    /// - [`crate::KwaversError::InvalidInput`] for a non-positive wave speed or
    ///   mismatched columns; forward and backend errors otherwise.
    ///
    pub fn compute_pde_residual(
        &self,
        x: &Var<f32, B>,
        t: &Var<f32, B>,
        wave_speed: f64,
    ) -> KwaversResult<Var<f32, B>> {
        let input = stack_columns([x, t])?;
        let forward = |input: &Var<f32, B>| -> KwaversResult<Var<f32, B>> {
            let [x, t] = split_columns::<B, 2>(input)?;
            self.forward(&x, &t)
        };
        let stencil = CentralStencil::<B, _, 2>::physical(forward, &input, 1, wave_speed)?;
        let c_squared = (wave_speed * wave_speed) as f32;
        be(coeus_autograd::sub(
            &stencil.second(1)?,
            &be(coeus_autograd::scalar_mul(&stencil.second(0)?, c_squared))?,
        ))
    }

    /// Compute physics-informed loss function with all components
    ///
    /// Combines data fidelity, PDE residual, and boundary condition losses into
    /// a single multi-objective loss function for physics-informed learning.
    ///
    /// ## Loss Function Specification
    ///
    /// **L_total = λ_data × L_data + λ_pde × L_pde + λ_bc × L_bc**
    ///
    /// # Arguments
    ///
    /// * `x_data` - Spatial coordinates of training data [n_data, 1]
    /// * `t_data` - Time coordinates of training data [n_data, 1]
    /// * `u_data` - Field values at training points [n_data, 1]
    /// * `x_collocation` - Spatial coordinates for PDE residual [n_colloc, 1]
    /// * `t_collocation` - Time coordinates for PDE residual [n_colloc, 1]
    /// * `x_boundary` - Spatial coordinates at boundaries [n_bc, 1]
    /// * `t_boundary` - Time coordinates at boundaries [n_bc, 1]
    /// * `u_boundary` - Boundary condition values [n_bc, 1]
    /// * `wave_speed` - Speed of sound c (m/s)
    /// * `loss_weights` - Weights for loss components (λ_data, λ_pde, λ_bc)
    ///
    /// # Returns
    ///
    /// Tuple of `(total_loss, data_loss, pde_loss, bc_loss)` where each is a
    /// scalar tensor with shape `[1]`.
    /// `pde_loss` is `mean((r / c²)²)`, the residual in units of `∂²u/∂x²`.
    ///
    /// # Errors
    ///
    /// - Propagates any [`crate::KwaversError`] from the component
    ///   loss evaluations and autograd ops.
    ///
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)] // 4 independent scalar losses (total, data, pde, bc); no cohesive grouping
    pub fn compute_physics_loss(
        &self,
        x_data: &Var<f32, B>,
        t_data: &Var<f32, B>,
        u_data: &Var<f32, B>,
        x_collocation: &Var<f32, B>,
        t_collocation: &Var<f32, B>,
        x_boundary: &Var<f32, B>,
        t_boundary: &Var<f32, B>,
        u_boundary: &Var<f32, B>,
        wave_speed: f64,
        loss_weights: LossWeights,
    ) -> KwaversResult<(Var<f32, B>, Var<f32, B>, Var<f32, B>, Var<f32, B>)> {
        let u_pred_data = self.forward(x_data, t_data)?;
        let data_diff = be(coeus_autograd::sub(&u_pred_data, u_data))?;
        let data_loss = be(coeus_autograd::mean(&be(coeus_autograd::mul(
            &data_diff, &data_diff,
        ))?))?;

        // L_pde = mean((r / c²)²): the residual in units of u_xx, so the PDE
        // weight is independent of c. Unscaled, a live residual (#1445) of
        // order c²u_xx ~ 1e5 dominates the loss and diverges the optimizer.
        let residual = self.compute_pde_residual(x_collocation, t_collocation, wave_speed)?;
        let inv_c_squared = (1.0 / (wave_speed * wave_speed)) as f32;
        let scaled = be(coeus_autograd::scalar_mul(&residual, inv_c_squared))?;
        let pde_loss = be(coeus_autograd::mean(&be(coeus_autograd::mul(
            &scaled, &scaled,
        ))?))?;

        let u_pred_boundary = self.forward(x_boundary, t_boundary)?;
        let bc_diff = be(coeus_autograd::sub(&u_pred_boundary, u_boundary))?;
        let bc_loss = be(coeus_autograd::mean(&be(coeus_autograd::mul(
            &bc_diff, &bc_diff,
        ))?))?;

        let total_loss = be(coeus_autograd::add(
            &be(coeus_autograd::add(
                &be(coeus_autograd::scalar_mul(
                    &data_loss,
                    loss_weights.data as f32,
                ))?,
                &be(coeus_autograd::scalar_mul(
                    &pde_loss,
                    loss_weights.pde as f32,
                ))?,
            ))?,
            &be(coeus_autograd::scalar_mul(
                &bc_loss,
                loss_weights.boundary as f32,
            ))?,
        ))?;

        Ok((total_loss, data_loss, pde_loss, bc_loss))
    }
}
