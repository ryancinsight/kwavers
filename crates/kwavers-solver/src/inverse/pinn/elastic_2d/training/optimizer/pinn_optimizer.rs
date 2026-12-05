//! `PINNOptimizer` — gradient descent optimizer for PINN training.
//!
//! Wraps `coeus_optim`'s native `SGD` (with optional built-in momentum),
//! `Adam`, and `AdamW` optimizers. Weight decay for `SGD`/`SGDMomentum`/
//! `Adam` uses coupled L2 weight decay; `AdamW` uses decoupled weight decay.
//! applied manually by adding `weight_decay * param` to each parameter's
//! gradient before the optimizer step, since `coeus_optim::{SGD, Adam}`
//! have no built-in weight-decay parameter (unlike `AdamW`, which is
//! decoupled and passes `weight_decay` natively to `AdamW::new`).

use crate::inverse::pinn::be;
use coeus_autograd::{Parameter, Var};
use coeus_optim::{Adam, AdamW, Optimizer as CoeusOptimizer, SGD};

use super::super::scheduler::LRScheduler;
use super::types::OptimizerAlgorithm;
use crate::inverse::pinn::elastic_2d::model::ElasticPINN2D;
use crate::inverse::pinn::ml::coeus_forward::map_backend;
use kwavers_core::error::KwaversResult;

/// Stateful optimizer backing every algorithm — `coeus_optim`'s SGD already
/// carries its own momentum/velocity state, so `SGD` and `SGDMomentum` share
/// one variant (momentum = 0.0 for plain SGD).
enum Backend<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> {
    Sgd(SGD<f32, B>),
    Adam(Adam<f32, B>),
    AdamW(AdamW<f32, B>),
}

/// Gradient descent optimizer for PINN training.
///
/// Supported algorithms:
/// - `SGD` — plain stochastic gradient descent (`coeus_optim::SGD`, momentum = 0).
/// - `SGDMomentum` — `coeus_optim::SGD` with nonzero momentum.
/// - `Adam` — `coeus_optim::Adam` (full first/second-moment update + bias correction).
/// - `AdamW` — `coeus_optim::AdamW` (decoupled weight decay).
pub struct PINNOptimizer<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> {
    /// Optimization algorithm.
    pub algorithm: OptimizerAlgorithm,
    /// Learning rate last configured with the backend.
    pub learning_rate: f64,
    /// Weight decay (L2 for `SGD`/`SGDMomentum`/`Adam`, decoupled for `AdamW`).
    pub weight_decay: f64,
    backend: Backend<B>,
    cosine_horizon: Option<usize>,
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> std::fmt::Debug
    for PINNOptimizer<B>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PINNOptimizer")
            .field("algorithm", &self.algorithm)
            .field("learning_rate", &self.learning_rate)
            .field("weight_decay", &self.weight_decay)
            .finish_non_exhaustive()
    }
}

/// Add `weight_decay * param` to each parameter's accumulated gradient
/// (coupled L2 regularization) before an optimizer step.
fn apply_coupled_weight_decay<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default>(
    params: &[Parameter<f32, B>],
    weight_decay: f64,
) -> KwaversResult<()> {
    if weight_decay <= 0.0 {
        return Ok(());
    }
    let wd = weight_decay as f32;
    for p in params {
        if let Some(grad) = p.var.grad() {
            let decayed = be(coeus_autograd::add(
                &be(Var::new(grad, false))?,
                &be(coeus_autograd::scalar_mul(
                    &be(Var::new(p.var.tensor.clone(), false))?,
                    wd,
                ))?,
            ))?;
            p.var.set_grad(decayed.tensor);
        }
    }
    Ok(())
}

fn to_named_parameters<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default>(
    params: Vec<Var<f32, B>>,
) -> Vec<Parameter<f32, B>> {
    params
        .into_iter()
        .enumerate()
        .map(|(index, var)| Parameter::new(var, format!("p{index}")))
        .collect()
}

fn vars_from_parameters<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default>(
    params: &[Parameter<f32, B>],
) -> Vec<Var<f32, B>> {
    params
        .iter()
        .map(|parameter| parameter.var.clone())
        .collect()
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PINNOptimizer<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Create a plain SGD optimizer.
    ///
    /// # Errors
    ///
    /// Returns the optimizer-backend error when `SGD::new` rejects the
    /// model parameters (e.g. empty parameter set).
    ///
    pub fn sgd(
        model: &ElasticPINN2D<B>,
        learning_rate: f64,
        weight_decay: f64,
    ) -> KwaversResult<Self> {
        Ok(Self {
            algorithm: OptimizerAlgorithm::SGD,
            learning_rate,
            weight_decay,
            cosine_horizon: None,
            backend: Backend::Sgd(be(SGD::new(
                to_named_parameters(model.parameters()),
                learning_rate as f32,
                0.0,
            ))?),
        })
    }

    /// Create an SGD-with-momentum optimizer (`coeus_optim::SGD`, velocity-accumulating).
    ///
    /// # Errors
    ///
    /// Returns the optimizer-backend error when `SGD::new` rejects the
    /// model parameters (e.g. empty parameter set).
    ///
    pub fn sgd_momentum(
        model: &ElasticPINN2D<B>,
        learning_rate: f64,
        weight_decay: f64,
        momentum: f64,
    ) -> KwaversResult<Self> {
        Ok(Self {
            algorithm: OptimizerAlgorithm::SGDMomentum,
            learning_rate,
            weight_decay,
            cosine_horizon: None,
            backend: Backend::Sgd(be(SGD::new(
                to_named_parameters(model.parameters()),
                learning_rate as f32,
                momentum as f32,
            ))?),
        })
    }

    /// Create an Adam optimizer (`coeus_optim::Adam`, full moment update).
    ///
    /// `weight_decay > 0` adds coupled L2 regularization; use [`Self::adamw`] for
    /// decoupled weight decay.
    ///
    /// # Errors
    ///
    /// Returns the optimizer-backend error when `Adam::new` rejects the
    /// model parameters (e.g. empty parameter set).
    ///
    pub fn adam(
        model: &ElasticPINN2D<B>,
        learning_rate: f64,
        weight_decay: f64,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
    ) -> KwaversResult<Self> {
        Ok(Self {
            algorithm: OptimizerAlgorithm::Adam,
            learning_rate,
            weight_decay,
            cosine_horizon: None,
            backend: Backend::Adam(be(Adam::new(
                to_named_parameters(model.parameters()),
                learning_rate as f32,
                beta1 as f32,
                beta2 as f32,
                epsilon as f32,
            ))?),
        })
    }

    /// Create an AdamW optimizer (`coeus_optim::AdamW`, decoupled weight decay).
    ///
    /// # Errors
    ///
    /// Returns the optimizer-backend error when `AdamW::new` rejects the
    /// model parameters (e.g. empty parameter set).
    ///
    pub fn adamw(
        model: &ElasticPINN2D<B>,
        learning_rate: f64,
        weight_decay: f64,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
    ) -> KwaversResult<Self> {
        Ok(Self {
            algorithm: OptimizerAlgorithm::AdamW,
            learning_rate,
            weight_decay,
            cosine_horizon: None,
            backend: Backend::AdamW(be(AdamW::new(
                to_named_parameters(model.parameters()),
                learning_rate as f32,
                beta1 as f32,
                beta2 as f32,
                epsilon as f32,
                weight_decay as f32,
            ))?),
        })
    }

    pub(in crate::inverse::pinn::elastic_2d::training) fn training_cosine_horizon(
        &self,
        epoch: usize,
        requested: usize,
    ) -> usize {
        if epoch == 0 {
            return requested;
        }
        self.cosine_horizon
            .unwrap_or(LRScheduler::STANDALONE_COSINE_HORIZON)
    }

    pub(in crate::inverse::pinn::elastic_2d::training) fn bind_cosine_horizon(
        &mut self,
        horizon: usize,
    ) {
        self.cosine_horizon = Some(horizon);
    }

    /// Set the rate for subsequent steps without resetting optimizer state.
    pub fn set_learning_rate(&mut self, learning_rate: f64) {
        let rate = <f32 as coeus_core::FloatElement>::from_f64(learning_rate);
        match &mut self.backend {
            Backend::Sgd(opt) => opt.set_lr(rate),
            Backend::Adam(opt) => opt.set_lr(rate),
            Backend::AdamW(opt) => opt.set_lr(rate),
        }
        self.learning_rate = learning_rate;
    }

    /// Perform one optimization step, writing the updated parameters back
    /// into `model`. Gradients must already be accumulated on `model`'s
    /// parameters (e.g. via a prior `.backward()` call).
    ///
    /// # Errors
    ///
    /// Returns a solver error when the selected Coeus optimizer backend
    /// cannot update its parameters.
    pub fn step(&mut self, model: &mut ElasticPINN2D<B>) -> KwaversResult<()> {
        match &mut self.backend {
            Backend::Sgd(opt) => {
                apply_coupled_weight_decay(&opt.params, self.weight_decay)?;
                map_backend(opt.step(), "elastic PINN SGD step")?;
                let updated = vars_from_parameters(&opt.params);
                model.load_parameters(&updated);
            }
            Backend::Adam(opt) => {
                apply_coupled_weight_decay(&opt.params, self.weight_decay)?;
                map_backend(opt.step(), "elastic PINN Adam step")?;
                let updated = vars_from_parameters(&opt.params);
                model.load_parameters(&updated);
            }
            Backend::AdamW(opt) => {
                map_backend(opt.step(), "elastic PINN AdamW step")?;
                let updated = vars_from_parameters(&opt.params);
                model.load_parameters(&updated);
            }
        }
        Ok(())
    }
}
