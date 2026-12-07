use aequitas::systems::si::quantities::{
    Dimensionless, Length, MassDensity, SpecificHeatCapacity, ThermalConductivity,
    ThermalDiffusivity, Time, Velocity,
};
use hyperion::quantity::EnergyFluence;
use kwavers_medium::optical_map::OpticalPropertyMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpticalModel {
    Diffusion,
    MonteCarlo,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IlluminationGeometry {
    PencilBeam {
        origin: [Length; 3],
        direction: [Dimensionless; 3],
    },
    IsotropicPoint {
        origin: [Length; 3],
    },
}

#[derive(Debug, Clone)]
pub struct MonteCarloModelConfig {
    pub photon_count: usize,
    pub max_steps: usize,
    pub russian_roulette_threshold: f64,
    pub russian_roulette_survival: f64,
    pub boundary_reflection: bool,
}

impl Default for MonteCarloModelConfig {
    fn default() -> Self {
        Self {
            photon_count: 100_000,
            max_steps: 10_000,
            russian_roulette_threshold: 1e-3,
            russian_roulette_survival: 0.1,
            boundary_reflection: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ThermoelasticProperties {
    pub density: MassDensity,
    pub sound_speed: Velocity,
    pub specific_heat: SpecificHeatCapacity,
    pub thermal_conductivity: ThermalConductivity,
}

impl ThermoelasticProperties {
    #[must_use]
    pub fn thermal_diffusivity(&self) -> ThermalDiffusivity {
        self.thermal_conductivity / (self.density * self.specific_heat)
    }

    /// Compatibility adapter for callers expecting coherent SI scalars.
    #[must_use]
    pub fn thermal_diffusivity_m2_s(&self) -> f64 {
        self.thermal_diffusivity().into_base()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PhotoacousticAcousticConfig {
    pub speed_of_sound: Velocity,
    pub cfl_factor: Dimensionless,
    pub num_time_steps: usize,
    pub snapshot_interval: usize,
}

#[derive(Debug, Clone)]
pub struct PhotoacousticReconstructionConfig {
    pub grid_size: [usize; 3],
    pub sound_speed: Velocity,
    pub sensor_positions: Vec<[Length; 3]>,
}

#[derive(Debug, Clone)]
pub struct PhotoacousticSolverConfig {
    pub optical_model: OpticalModel,
    pub illumination: IlluminationGeometry,
    pub pulse_duration: Time,
    pub incident_fluence: EnergyFluence<f64>,
    pub acoustic: PhotoacousticAcousticConfig,
    pub thermoelastic: ThermoelasticProperties,
    pub monte_carlo: MonteCarloModelConfig,
}

#[derive(Debug, Clone)]
pub struct PhotoacousticExecutionConfig {
    pub solver: PhotoacousticSolverConfig,
    pub optical_map: OpticalPropertyMap,
    pub reconstruction: PhotoacousticReconstructionConfig,
    pub wavelength: Length,
}
