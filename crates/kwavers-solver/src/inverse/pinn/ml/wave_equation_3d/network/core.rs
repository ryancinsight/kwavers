//! Neural network architecture for 3D wave equation PINN
//!
//! This module implements the core neural network that learns the wave equation solution.
//! The network takes spatiotemporal coordinates (x, y, z, t) as input and predicts the
//! displacement/pressure field u(x, y, z, t).
//!
//! ## Architecture
//!
//! - Input layer: (x, y, z, t) → hidden_dim
//! - Hidden layers: Fully connected with tanh activation
//! - Output layer: hidden_dim → u (scalar field)
//!
//! ## PDE Residual Computation
//!
//! The `compute_pde_residual` method computes the residual of the wave equation:
//!
//! R = ∂²u/∂t² - c²(∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²)
//!
//! Spatial and temporal derivatives come from the shared central stencil with a
//! physical step per axis (`autodiff_utils::CentralStencil`).

use crate::inverse::pinn::be;
use coeus_autograd::Var;
use coeus_nn::{Linear, Module};

use kwavers_core::error::{KwaversError, KwaversResult};

use super::super::config::PinnConfig3D;
use crate::inverse::pinn::ml::autodiff_utils::{split_columns, stack_columns, CentralStencil};
use crate::inverse::pinn::ml::coeus_forward::map_forward;

/// Neural network for 3D wave equation PINN
///
/// This network learns to approximate solutions u(x, y, z, t) to the 3D wave equation
/// using physics-informed training with PDE residual enforcement.
pub struct PINN3DNetwork<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> {
    /// Input layer: (x, y, z, t) → hidden[0]
    input_layer: Linear<f32, B>,
    /// Hidden layers
    hidden_layers: Vec<Linear<f32, B>>,
    /// Output layer: hidden[last] → u
    output_layer: Linear<f32, B>,
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> Clone for PINN3DNetwork<B> {
    fn clone(&self) -> Self {
        Self {
            input_layer: self.input_layer.clone(),
            hidden_layers: self.hidden_layers.clone(),
            output_layer: self.output_layer.clone(),
        }
    }
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> std::fmt::Debug
    for PINN3DNetwork<B>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PINN3DNetwork")
            .field("hidden_layer_count", &(self.hidden_layers.len()))
            .finish_non_exhaustive()
    }
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PINN3DNetwork<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Create a new PINN network with the specified architecture
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    pub fn new(config: &PinnConfig3D) -> KwaversResult<Self> {
        config.validate()?;
        let input_size = 4; // (x, y, z, t)
        let output_size = 1; // u

        let first_hidden = *config
            .hidden_layers
            .first()
            .ok_or_else(|| KwaversError::InvalidInput("Hidden layers must be non-empty".into()))?;
        let input_layer = Linear::new(input_size, first_hidden, true)
            .map_err(|error| crate::inverse::pinn::layer_construction_failed("input", error))?;

        let mut hidden_layers = Vec::new();
        for window in config.hidden_layers.windows(2) {
            let [in_features, out_features] = window else {
                continue;
            };
            hidden_layers.push(Linear::new(*in_features, *out_features, true).map_err(
                |error| crate::inverse::pinn::layer_construction_failed("hidden", error),
            )?);
        }

        let last_hidden = *config
            .hidden_layers
            .last()
            .ok_or_else(|| KwaversError::InvalidInput("Hidden layers must be non-empty".into()))?;
        let output_layer = Linear::new(last_hidden, output_size, true)
            .map_err(|error| crate::inverse::pinn::layer_construction_failed("output", error))?;

        Ok(Self {
            input_layer,
            hidden_layers,
            output_layer,
        })
    }

    pub fn hidden_layer_count(&self) -> usize {
        self.hidden_layers.len()
    }

    /// Flatten all layer parameters (weights and biases) in forward order.
    pub fn parameters(&self) -> Vec<Var<f32, B>> {
        let mut params = self.input_layer.parameters();
        for layer in &self.hidden_layers {
            params.extend(layer.parameters());
        }
        params.extend(self.output_layer.parameters());
        params
    }

    /// Write updated parameter values back into the network's layers.
    ///
    /// `coeus_tensor::Tensor` storage is copy-on-write, so a clone taken via
    /// `parameters()` detaches from the network on first mutation; an
    /// optimizer that mutates its own owned copy needs this round-trip to
    /// propagate updates back.
    pub fn load_parameters(&mut self, params: &[Var<f32, B>]) {
        let mut offset = 0;
        let n = self.input_layer.parameters().len();
        self.input_layer
            .load_parameters(&params[offset..offset + n]);
        offset += n;
        for layer in &mut self.hidden_layers {
            let n = layer.parameters().len();
            layer.load_parameters(&params[offset..offset + n]);
            offset += n;
        }
        let n = self.output_layer.parameters().len();
        self.output_layer
            .load_parameters(&params[offset..offset + n]);
    }

    /// Forward pass through the network
    ///
    /// `u = NN(x, y, z, t) = be(tanh(W_L be(tanh(...tanh(W_1[x, y, z, t] + b_1)...))? + b_L))?`.
    ///
    /// # Errors
    ///
    /// - Propagates any [`crate::KwaversError`] from concatenation,
    ///   the layer forwards, and autograd ops.
    ///
    pub fn forward(
        &self,
        x: &Var<f32, B>,
        y: &Var<f32, B>,
        z: &Var<f32, B>,
        t: &Var<f32, B>,
    ) -> KwaversResult<Var<f32, B>> {
        let input = be(coeus_autograd::cat(&[x, y, z, t], 1))?;
        let mut output = be(coeus_autograd::tanh(&map_forward(
            self.input_layer.forward(&input),
            "PINN 3D input layer",
        )?))?;

        for layer in &self.hidden_layers {
            output = be(coeus_autograd::tanh(&map_forward(
                layer.forward(&output),
                "PINN 3D hidden layer",
            )?))?;
        }

        map_forward(self.output_layer.forward(&output), "PINN 3D output layer")
    }

    /// Compute the residual `R = ∂²u/∂t² − c²(x,y,z)∇²u` of the 3D wave
    /// equation at the collocation points.
    ///
    /// The second derivatives come from the shared central stencil
    /// (`autodiff_utils::CentralStencil`) with a physical step per axis:
    /// `h = 1.9e-2·L` from the spread `L` of each spatial column and
    /// `h_t = min h_space / max c`, so `ω h_t ≤ k h_space` for any wave with
    /// `ω = c k`. The former step `1e-3` in every coordinate aliased time on
    /// the documented unit cube at `c = 1500` (kwavers #1447).
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if a wave speed is not
    ///   finite and positive; forward and backend errors otherwise.
    pub fn compute_pde_residual(
        &self,
        x: &Var<f32, B>,
        y: &Var<f32, B>,
        z: &Var<f32, B>,
        t: &Var<f32, B>,
        wave_speed: impl Fn(f32, f32, f32) -> KwaversResult<f32>,
    ) -> KwaversResult<Var<f32, B>>
    where
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let c_values: Vec<f32> = x
            .tensor
            .as_slice()
            .iter()
            .zip(y.tensor.as_slice())
            .zip(z.tensor.as_slice())
            .map(|((&xv, &yv), &zv)| wave_speed(xv, yv, zv))
            .collect::<KwaversResult<Vec<f32>>>()?;
        if c_values.iter().any(|c| !c.is_finite() || *c <= 0.0) {
            return Err(KwaversError::InvalidInput(
                "Wave speed values must be finite and positive".into(),
            ));
        }
        let c_max = c_values.iter().copied().fold(0.0_f32, f32::max);

        let input = stack_columns([x, y, z, t])?;
        let forward = |input: &Var<f32, B>| -> KwaversResult<Var<f32, B>> {
            let [x, y, z, t] = split_columns::<B, 4>(input)?;
            self.forward(&x, &y, &z, &t)
        };
        let stencil = CentralStencil::<B, _, 4>::physical(forward, &input, 3, f64::from(c_max))?;
        let laplacian = be(coeus_autograd::add(
            &be(coeus_autograd::add(
                &stencil.second(0)?,
                &stencil.second(1)?,
            ))?,
            &stencil.second(2)?,
        ))?;

        let c_squared: Vec<f32> = c_values.iter().map(|&c| c * c).collect();
        let c_squared_var = be(Var::new(
            be(coeus_tensor::Tensor::from_slice_on(
                vec![c_squared.len(), 1],
                &c_squared,
                &B::default(),
            ))?,
            false,
        ))?;

        // PDE residual: R = ∂²u/∂t² - c²∇²u
        be(coeus_autograd::sub(
            &stencil.second(3)?,
            &be(coeus_autograd::mul(&laplacian, &c_squared_var))?,
        ))
    }
}
