//! Concrete implementation of PinnBeamformingProvider for Coeus-backed PINNs.
//!
//! This module provides the bridge between the solver layer's PINN implementations
//! and the solver interface's PinnBeamformingProvider trait.
//!
//! ## Architecture
//!
//! ```text
//! Analysis Layer (Layer 4)
//!     ↓ uses trait
//! solver::interface::pinn_beamforming (trait definition)
//!     ↑ implements
//! PinnBeamformingAdapter (this module)
//!     ↓ wraps
//! PINN implementations (Solver Layer 2)
//! ```

use crate::interface::pinn_beamforming::{
    BeamformingTrainingMetrics, InterfacePinnBeamformingResult, ModelInfo, PinnBeamformingConfig,
    PinnBeamformingProvider, PinnBeamformingUncertaintyConfig,
};
use kwavers_core::error::{KwaversError, KwaversResult, SystemError};
use leto::Array3;
use std::sync::{Arc, Mutex};

#[cfg(test)]
use crate::inverse::pinn::ml::LossWeights;
use crate::inverse::pinn::ml::{PinnConfig, PinnWave1D};

/// Adapter that implements PinnBeamformingProvider using coeus-backed PINNs.
///
/// This adapter maintains the PINN model internally and translates between
/// the solver-agnostic interface types and the network's `Var`-based types.
impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> std::fmt::Debug
    for PinnBeamformingAdapter<B>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnBeamformingAdapter")
            .field("config", &self.config)
            .field("is_trained", &self.is_trained)
            .field("metadata", &self.metadata)
            .field("model", &"<Arc<Mutex<Option<PinnWave1D>>>>")
            .finish()
    }
}

pub struct PinnBeamformingAdapter<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> {
    /// Underlying PINN model
    model: Arc<Mutex<Option<PinnWave1D<B>>>>,
    /// Model configuration
    config: PinnConfig,
    /// Is model trained?
    is_trained: bool,
    /// Model metadata
    metadata: ModelInfo,
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PinnBeamformingAdapter<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Create new adapter with the given configuration.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(config: PinnConfig) -> KwaversResult<Self> {
        let metadata = ModelInfo {
            name: "Coeus PINN 1D Wave Beamformer".to_string(),
            version: "1.0.0".to_string(),
            num_parameters: Self::estimate_parameters(&config),
            dimensions: vec![1], // 1D wave equation
            is_trained: false,
        };

        Ok(Self {
            model: Arc::new(Mutex::new(None)),
            config,
            is_trained: false,
            metadata,
        })
    }

    /// Estimate number of parameters in the model.
    fn estimate_parameters(config: &PinnConfig) -> usize {
        // Estimate based on typical PINN architecture: (x,t) -> hidden layers -> u
        let input_size = 2; // Spatiotemporal coordinates
        let output_size = 1; // Scalar field

        if config.hidden_layers.is_empty() {
            return input_size * output_size;
        }

        // Input to first hidden layer
        let mut params = input_size * config.hidden_layers[0] + config.hidden_layers[0];

        // Hidden layers
        for i in 0..(config.hidden_layers.len()).saturating_sub(1) {
            params +=
                config.hidden_layers[i] * config.hidden_layers[i + 1] + config.hidden_layers[i + 1];
            // weights + biases
        }

        // Last hidden to output
        params +=
            config.hidden_layers[(config.hidden_layers.len()) - 1] * output_size + output_size;

        params
    }

    /// Initialize the PINN model if not already created.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn ensure_model_initialized(&self) -> KwaversResult<()> {
        let mut model_lock = self
            .model
            .lock()
            .map_err(|e| KwaversError::InternalError(format!("Failed to lock model: {}", e)))?;

        if model_lock.is_none() {
            let model = PinnWave1D::new(self.config.clone())?;
            *model_lock = Some(model);
        }

        Ok(())
    }
}

impl<B> PinnBeamformingProvider for PinnBeamformingAdapter<B>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_ops::CpuBackend
        + Default
        + std::fmt::Debug
        + Send
        + Sync
        + 'static,
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    fn beamform(
        &self,
        rf_data: &Array3<f32>,
        _config: &PinnBeamformingConfig,
    ) -> KwaversResult<InterfacePinnBeamformingResult> {
        if !self.is_trained {
            return Err(KwaversError::InvalidInput(
                "PinnBeamformingAdapter::beamform requires a trained adapter".into(),
            ));
        }
        let _ = rf_data;
        Err(KwaversError::System(SystemError::FeatureNotAvailable {
            feature: "PinnBeamformingAdapter::beamform".to_string(),
            reason: "Not yet conditioned on rf_data; use an RF-driven beamformer (e.g. DAS/MVDR)."
                .to_string(),
        }))
    }

    fn train(
        &mut self,
        training_data: &[(Array3<f32>, Array3<f32>)],
        _config: &PinnBeamformingConfig,
    ) -> KwaversResult<BeamformingTrainingMetrics> {
        let _ = training_data;
        Err(KwaversError::System(SystemError::FeatureNotAvailable {
            feature: "PinnBeamformingAdapter::train".to_string(),
            reason: "Does not yet condition on RF inputs or rescale wave speed c*T/L into normalized (x, t) coordinates.".to_string(),
        }))
    }

    fn estimate_uncertainty(
        &self,
        rf_data: &Array3<f32>,
        config: &PinnBeamformingUncertaintyConfig,
    ) -> KwaversResult<Array3<f32>> {
        self.ensure_model_initialized()?;

        if config.bayesian_enabled {
            // MC dropout requires stochastic PINN layers not present in the current architecture.
            return Err(KwaversError::System(SystemError::FeatureNotAvailable {
                feature: "Bayesian MC-dropout uncertainty".to_string(),
                reason: "Current PINN architecture has no dropout layers; \
                         add stochastic dropout to the network and retrain."
                    .to_string(),
            }));
        }

        // Simple signal-based uncertainty (higher for weaker signals)
        Ok(rf_data.mapv(|v| 1.0 / (v.abs() + 1.0)))
    }

    fn is_ready(&self) -> bool {
        self.is_trained
    }

    fn model_info(&self) -> ModelInfo {
        self.metadata.clone()
    }
}

/// Factory function to create a PINN beamforming provider.
/// # Errors
/// - Propagates any [`crate::KwaversError`] returned by called functions.
///
#[cfg(feature = "pinn")]
pub fn create_pinn_beamforming_provider() -> KwaversResult<Box<dyn PinnBeamformingProvider>> {
    type Backend = coeus_core::MoiraiBackend;

    let config = PinnConfig::default();
    let adapter = PinnBeamformingAdapter::<Backend>::new(config)?;
    Ok(Box::new(adapter))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adapter_creation() {
        type Backend = coeus_core::MoiraiBackend;
        let config = PinnConfig::default();

        let result = PinnBeamformingAdapter::<Backend>::new(config);
        let _adapter = result.unwrap();
    }

    #[test]
    fn test_parameter_estimation() {
        let config = PinnConfig {
            hidden_layers: vec![64, 64],
            learning_rate: 1e-3,
            loss_weights: LossWeights::default(),
            num_collocation_points: 10_000,
        };

        let params =
            PinnBeamformingAdapter::<coeus_core::MoiraiBackend>::estimate_parameters(&config);

        // Expected: (2*64+64) + (64*64+64) + (64*1+1) = 192 + 4160 + 65 = 4417
        assert_eq!(params, 4417);
    }

    #[test]
    fn test_model_info() {
        type Backend = coeus_core::MoiraiBackend;
        let config = PinnConfig::default();

        let adapter = PinnBeamformingAdapter::<Backend>::new(config).unwrap();
        let info = adapter.model_info();

        assert_eq!(info.name, "Coeus PINN 1D Wave Beamformer");
        assert!(!info.is_trained);
        assert_eq!(info.dimensions, vec![1]);
        assert!(info.num_parameters > 0);
    }
}
