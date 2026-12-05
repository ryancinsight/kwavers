//! Core data structures for transcranial treatment planning

use aequitas::systems::si::dimensions;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::constants::medical::{MI_LIMIT_SOFT_TISSUE, THERMAL_SAFETY_TEMPERATURE_LIMIT_C};
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use leto::{Array3, QuantityField};

/// Treatment target volume in brain coordinates
#[derive(Debug, Clone)]
pub struct TranscranialTargetVolume {
    /// Target center (x, y, z) in mm relative to brain origin
    pub center: [f64; 3],
    /// Target dimensions (width, height, depth) in mm
    pub dimensions: [f64; 3],
    /// Target shape (ellipsoidal, rectangular, etc.)
    pub shape: TranscranialTargetShape,
    /// Clinical priority (1-10, higher = more critical)
    pub priority: u8,
    /// Maximum allowable temperature (°C)
    pub max_temperature: f64,
    /// Required acoustic intensity (W/cm²)
    pub required_intensity: f64,
}

/// Permissible shapes for treatment targets
#[derive(Debug, Clone)]
pub enum TranscranialTargetShape {
    /// Ellipsoidal target
    Ellipsoidal,
    /// Rectangular target
    Rectangular,
    /// Custom shape defined by mask
    Custom(Array3<bool>),
}

/// Complete treatment plan for tFUS session
#[derive(Debug)]
pub struct TranscranialTreatmentPlan {
    /// Patient identifier
    pub patient_id: String,
    /// Treatment targets
    pub targets: Vec<TranscranialTargetVolume>,
    /// Skull CT data (Hounsfield units)
    pub skull_ct: Array3<f64>,
    /// Optimal transducer positions and phases
    pub transducer_setup: TransducerSetup,
    /// Predicted acoustic field in brain
    pub acoustic_field: Array3<f64>,
    /// Predicted temperature field
    pub temperature_field: Array3<f64>,
    /// Safety margins and constraints
    pub safety_constraints: TranscranialSafetyConstraints,
    /// Estimated treatment time (seconds)
    pub treatment_time: f64,
}

/// Transducer array configuration
#[derive(Debug, Clone)]
pub struct TransducerSetup {
    /// Number of transducer elements
    pub num_elements: usize,
    /// Element positions (x, y, z) in mm
    pub element_positions: Vec<[f64; 3]>,
    /// Element phases for aberration correction (radians)
    pub element_phases: Vec<f64>,
    /// Element amplitudes (normalized)
    pub element_amplitudes: Vec<f64>,
    /// Operating frequency (Hz)
    pub frequency: f64,
    /// Focal distance (mm)
    pub focal_distance: f64,
}

/// Safety constraints for treatment
#[derive(Debug, Clone)]
pub struct TranscranialSafetyConstraints {
    /// Maximum skull surface temperature (°C)
    pub max_skull_temp: f64,
    /// Maximum brain temperature (°C)
    pub max_brain_temp: f64,
    /// Maximum mechanical index
    pub max_mi: f64,
    /// Maximum thermal dose (CEM43)
    pub max_thermal_dose: f64,
    /// Minimum distance from skull-brain interface (mm)
    pub min_skull_distance: f64,
}

impl Default for TranscranialSafetyConstraints {
    fn default() -> Self {
        Self {
            max_skull_temp: 42.0,                               // °C
            max_brain_temp: THERMAL_SAFETY_TEMPERATURE_LIMIT_C, // °C
            max_mi: MI_LIMIT_SOFT_TISSUE,                       // Mechanical index limit
            max_thermal_dose: 240.0,                            // CEM43 for brain tissue
            min_skull_distance: 5.0,                            // mm
        }
    }
}

/// Transducer array specifications
#[derive(Debug, Clone)]
pub struct TranscranialTransducerSpecification {
    pub num_elements: usize,
    pub frequency: f64,
    pub focal_distance: f64,
    pub radius: f64,
    pub sound_speed: f64,
}

impl Default for TranscranialTransducerSpecification {
    fn default() -> Self {
        Self {
            num_elements: 1024,
            frequency: 650e3,                   // 650 kHz for brain therapy
            focal_distance: 120.0,              // mm
            radius: 80.0,                       // mm
            sound_speed: SOUND_SPEED_WATER_SIM, // coupling-medium baseline (m/s)
        }
    }
}

/// Skull acoustic properties derived from CT
#[derive(Debug)]
pub struct TranscranialSkullProperties {
    /// Longitudinal sound speed in canonical velocity units.
    pub sound_speed: QuantityField<dimensions::Velocity>,
    /// Mass density in canonical density units.
    pub density: QuantityField<dimensions::MassDensity>,
    /// Effective pressure-amplitude propagation loss at 1 MHz in Np/m.
    /// Not an intrinsic heating coefficient.
    pub attenuation: QuantityField<dimensions::ReciprocalLength>,
}

/// Prepared acoustic-only CT plan, using one scanner calibration for phase
/// correction and heterogeneous medium construction. It contains no qualified
/// intrinsic thermal absorption or clinical treatment authorization.
#[derive(Debug)]
pub struct PreparedCtAcousticPlan {
    grid: Grid,
    medium: HeterogeneousMedium,
    setup: TransducerSetup,
}

impl PreparedCtAcousticPlan {
    pub(crate) fn new(grid: Grid, medium: HeterogeneousMedium, setup: TransducerSetup) -> Self {
        Self {
            grid,
            medium,
            setup,
        }
    }

    /// Computational grid used for the phase correction and medium.
    #[must_use]
    pub const fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Calibrated medium for acoustic-only propagation.
    #[must_use]
    pub const fn medium(&self) -> &HeterogeneousMedium {
        &self.medium
    }

    /// Element geometry and phase corrections for calibrated source assembly.
    #[must_use]
    pub const fn transducer_setup(&self) -> &TransducerSetup {
        &self.setup
    }
}
