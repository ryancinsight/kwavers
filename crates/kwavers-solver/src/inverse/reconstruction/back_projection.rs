//! Universal back-projection reconstruction

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::{Array2, Array3};

use super::config::{ReconstructionConfig, ReconstructionFilterType, Reconstructor};
use super::filters::apply_reconstruction_filter;
use super::ubp::{reconstruct_points, Acquisition, ApproximateWeight, TraceLayout};

/// Universal back-projection for arbitrary geometries
/// Based on Xu & Wang (2005)
#[derive(Debug)]
pub struct UniversalBackProjection {
    /// Weight function for back-projection
    weight_function: WeightFunction,
}

#[derive(Debug, Clone)]
pub enum WeightFunction {
    /// Uniform weighting
    Uniform,
    /// Inverse-square position-only approximation; use ubp::reconstruct_surface for true solid angle.
    SolidAngle,
    /// Distance-based weighting
    Distance { power: f64 },
}

impl UniversalBackProjection {
    #[must_use]
    pub fn new(weight_function: WeightFunction) -> Self {
        Self { weight_function }
    }
}

impl Reconstructor for UniversalBackProjection {
    fn reconstruct(
        &self,
        sensor_data: &Array2<f64>,
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
        config: &ReconstructionConfig,
    ) -> KwaversResult<Array3<f64>> {
        config.validate()?;
        let weight = match self.weight_function {
            WeightFunction::Uniform => ApproximateWeight::Uniform,
            WeightFunction::SolidAngle => ApproximateWeight::InverseDistance { power: 2.0 },
            WeightFunction::Distance { power } => ApproximateWeight::InverseDistance { power },
        };
        // Keep the unfiltered route borrowed; no full trace clone is needed.
        let filtered;
        let data = if config.filter == ReconstructionFilterType::None {
            sensor_data
        } else {
            filtered = apply_reconstruction_filter(
                sensor_data,
                &config.filter,
                config.sampling_frequency,
            )?;
            &filtered
        };
        reconstruct_points(
            grid,
            data.view(),
            TraceLayout::SensorTime,
            sensor_positions,
            Acquisition::from_si(config.sound_speed, config.sampling_frequency, 0.0),
            weight,
        )
    }

    fn name(&self) -> &'static str {
        "Universal Back-Projection"
    }
}
