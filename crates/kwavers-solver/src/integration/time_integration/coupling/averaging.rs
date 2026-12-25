use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::Array3;
use std::collections::HashMap;

use super::TimeCoupling;

/// Averaging strategy for multi-rate integration
///
/// This strategy uses time-averaged coupling between components
#[derive(Debug)]
pub struct AveragingStrategy {
    /// Interpolation order
    interpolation_order: usize,
}

impl AveragingStrategy {
    /// Create a new averaging strategy
    #[must_use]
    pub fn new(interpolation_order: usize) -> Self {
        Self {
            interpolation_order,
        }
    }
}

impl TimeCoupling for AveragingStrategy {
    fn advance_coupled_system(
        &self,
        fields: &mut HashMap<String, Array3<f64>>,
        physics_components: &HashMap<String, Box<dyn crate::plugin::Plugin>>,
        subcycles: &HashMap<String, usize>,
        global_dt: f64,
        grid: &Grid,
    ) -> KwaversResult<()> {
        let _ = (
            self.interpolation_order,
            fields,
            physics_components,
            subcycles,
            global_dt,
            grid,
        );
        Err(kwavers_core::error::KwaversError::System(
            kwavers_core::error::SystemError::FeatureNotAvailable {
                feature: "MultiRateTimeIntegrator::AveragingStrategy".to_string(),
                reason: "Plugin RHS evaluation for multi-rate averaging is not yet wired; refusing to apply the former no-op loop and spatial Hermite smoothing proxy (#1398).".to_string(),
            },
        ))
    }
}
