use super::config::{
    PhotoacousticExecutionConfig, PhotoacousticReconstructionConfig, PhotoacousticSolverConfig,
};
use aequitas::systems::si::{quantities::Length, units::Nanometer};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_core::validation::validate_positive_finite;
use kwavers_grid::{Grid, GridDimensions};
use kwavers_medium::optical_map::OpticalPropertyMap;

#[derive(Debug, Clone)]
pub struct PhotoacousticScenario {
    pub grid: Grid,
    pub wavelength: Length,
    pub optical_map: OpticalPropertyMap,
    pub config: PhotoacousticSolverConfig,
    pub sensor_positions: Vec<[Length; 3]>,
}

impl PhotoacousticScenario {
    /// New.
    /// # Errors
    /// - Rejects invalid acquisition quantities or inconsistent geometry.
    ///
    pub fn new(
        grid: Grid,
        wavelength_nm: f64,
        optical_map: OpticalPropertyMap,
        config: PhotoacousticSolverConfig,
        sensor_positions_m: Vec<[f64; 3]>,
    ) -> KwaversResult<Self> {
        Self::new_typed(
            grid,
            Length::from_unit::<Nanometer>(wavelength_nm),
            optical_map,
            config,
            sensor_positions_m
                .into_iter()
                .map(|position| position.map(Length::from_base))
                .collect(),
        )
    }

    /// Construct a scenario from typed acquisition quantities.
    ///
    /// # Errors
    /// Rejects invalid wavelength, pulse, incident fluence, sensor coordinates,
    /// and optical-map geometry inconsistent with the simulation grid.
    pub fn new_typed(
        grid: Grid,
        wavelength: Length,
        optical_map: OpticalPropertyMap,
        config: PhotoacousticSolverConfig,
        sensor_positions: Vec<[Length; 3]>,
    ) -> KwaversResult<Self> {
        if sensor_positions.is_empty() {
            return Err(KwaversError::InvalidInput(
                "photoacoustic scenario requires at least one sensor".to_owned(),
            ));
        }
        for (name, value) in [
            ("wavelength", wavelength.into_base()),
            (
                "incident_fluence",
                config.incident_fluence.into_quantity().into_base(),
            ),
            ("pulse_duration", config.pulse_duration.into_base()),
            ("speed_of_sound", config.acoustic.speed_of_sound.into_base()),
            ("cfl_factor", config.acoustic.cfl_factor.into_base()),
        ] {
            validate_positive_finite(name, value, "must be finite and positive")?;
        }
        if optical_map.dimensions() != GridDimensions::from_grid(&grid) {
            return Err(KwaversError::InvalidInput(
                "optical map geometry must match the scenario grid".to_owned(),
            ));
        }
        if sensor_positions
            .iter()
            .flatten()
            .any(|value| !value.into_base().is_finite())
        {
            return Err(KwaversError::InvalidInput(
                "sensor coordinates must be finite".to_owned(),
            ));
        }
        Ok(Self {
            grid,
            wavelength,
            optical_map,
            config,
            sensor_positions,
        })
    }

    #[must_use]
    pub fn execution_config(&self) -> PhotoacousticExecutionConfig {
        PhotoacousticExecutionConfig {
            solver: self.config.clone(),
            optical_map: self.optical_map.clone(),
            reconstruction: PhotoacousticReconstructionConfig {
                grid_size: [self.grid.nx, self.grid.ny, self.grid.nz],
                sound_speed: self.config.acoustic.speed_of_sound,
                sensor_positions: self.sensor_positions.clone(),
            },
            wavelength: self.wavelength,
        }
    }
}
