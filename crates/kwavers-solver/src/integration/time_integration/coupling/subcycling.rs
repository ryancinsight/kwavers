use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::Array3;
use std::collections::HashMap;

use super::TimeCoupling;

/// Subcycling strategy for multi-rate integration
#[derive(Debug)]
pub struct SubcyclingStrategy {}

impl SubcyclingStrategy {
    /// Create a new subcycling strategy
    #[must_use]
    pub fn new(_max_subcycles: usize) -> Self {
        Self {}
    }
}

impl TimeCoupling for SubcyclingStrategy {
    fn advance_coupled_system(
        &self,
        fields: &mut HashMap<String, Array3<f64>>,
        physics_components: &HashMap<String, Box<dyn crate::plugin::Plugin>>,
        subcycles: &HashMap<String, usize>,
        global_dt: f64,
        grid: &Grid,
    ) -> KwaversResult<()> {
        let _ = (fields, physics_components, subcycles, global_dt, grid);
        Err(kwavers_core::error::KwaversError::System(
            kwavers_core::error::SystemError::FeatureNotAvailable {
                feature: "MultiRateTimeIntegrator::SubcyclingStrategy".to_string(),
                reason: "Plugin RHS evaluation for multi-rate subcycling is not yet wired; refusing to apply the former physics-independent 0.01 * index-Laplacian proxy.".to_string(),
            },
        ))
    }
}
