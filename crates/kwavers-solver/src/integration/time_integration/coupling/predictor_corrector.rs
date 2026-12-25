use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::Array3;
use std::collections::HashMap;

use super::TimeCoupling;

/// Predictor-corrector strategy for multi-rate integration
#[derive(Debug)]
pub struct PredictorCorrectorStrategy {
    /// Number of corrector iterations
    corrector_iterations: usize,
}

impl PredictorCorrectorStrategy {
    /// Create a new predictor-corrector strategy
    #[must_use]
    pub fn new(corrector_iterations: usize) -> Self {
        Self {
            corrector_iterations,
        }
    }
}

impl TimeCoupling for PredictorCorrectorStrategy {
    fn advance_coupled_system(
        &self,
        fields: &mut HashMap<String, Array3<f64>>,
        physics_components: &HashMap<String, Box<dyn crate::plugin::Plugin>>,
        subcycles: &HashMap<String, usize>,
        global_dt: f64,
        grid: &Grid,
    ) -> KwaversResult<()> {
        let _ = (
            self.corrector_iterations,
            fields,
            physics_components,
            subcycles,
            global_dt,
            grid,
        );
        Err(kwavers_core::error::KwaversError::System(
            kwavers_core::error::SystemError::FeatureNotAvailable {
                feature: "MultiRateTimeIntegrator::PredictorCorrectorStrategy".to_string(),
                reason: "Plugin RHS evaluation for multi-rate predictor-corrector is not yet wired; refusing to apply the former physics-independent multiplicative scaling proxy (#1398).".to_string(),
            },
        ))
    }
}
