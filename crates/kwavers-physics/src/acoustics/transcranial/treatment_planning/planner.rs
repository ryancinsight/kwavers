//! Treatment planner core orchestration

use super::types::{
    PreparedCtAcousticPlan, TranscranialSafetyConstraints, TranscranialTargetVolume,
    TranscranialTransducerSpecification, TranscranialTreatmentPlan,
};
use kwavers_core::constants::hu_mapping::CranialHuProfile;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_medium::CtMediumBuilder;
use leto::Array3;
use log::info;

/// Treatment planner for tFUS procedures
#[derive(Debug)]
pub struct TreatmentPlanner {
    /// Computational grid for brain volume
    pub(crate) brain_grid: Grid,
    /// Skull CT data (Hounsfield units), grid-aligned
    pub(crate) skull_ct: Array3<f64>,
    /// Shared scanner-specific acoustic calibration.
    pub(crate) calibration: CranialHuProfile,
}

impl TreatmentPlanner {
    /// Create new treatment planner
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new(brain_grid: &Grid, skull_ct_data: &Array3<f64>) -> KwaversResult<Self> {
        Self::with_calibration(brain_grid, skull_ct_data, CranialHuProfile::default())
    }

    /// Create a planner with an explicitly configured scanner calibration.
    ///
    /// # Errors
    /// Rejects a CT shape mismatch or nonfinite HU.
    pub fn with_calibration(
        brain_grid: &Grid,
        skull_ct_data: &Array3<f64>,
        calibration: CranialHuProfile,
    ) -> KwaversResult<Self> {
        let (nx, ny, nz) = brain_grid.dimensions();
        if skull_ct_data.shape() != [nx, ny, nz] || skull_ct_data.iter().any(|hu| !hu.is_finite()) {
            return Err(KwaversError::InvalidInput(
                "Invalid grid-aligned CT volume".into(),
            ));
        }
        Ok(Self {
            brain_grid: brain_grid.clone(),
            skull_ct: skull_ct_data.clone(),
            calibration,
        })
    }

    /// Prepare calibrated acoustic medium and transducer phases for a real solver.
    ///
    /// # Errors
    /// Rejects missing targets, invalid geometry or CT calibration.
    pub fn prepare_acoustic_plan(
        &self,
        targets: &[TranscranialTargetVolume],
        spec: &TranscranialTransducerSpecification,
    ) -> KwaversResult<PreparedCtAcousticPlan> {
        let setup = self.optimize_transducer_setup(targets, spec)?;
        let medium = CtMediumBuilder::new(&self.skull_ct, &self.brain_grid)
            .with_cranial_profile(self.calibration)
            .build()?;
        Ok(PreparedCtAcousticPlan::new(
            self.brain_grid.clone(),
            medium,
            setup,
        ))
    }

    /// Clinical/quantitative treatment planning is not qualified by the legacy
    /// homogeneous approximation. Use the acoustic preparation and simulation
    /// runner for research, with independently qualified thermal parameters.
    ///
    /// # Errors
    /// Returns FeatureNotAvailable until a calibrated heterogeneous thermal
    /// and safety backend is qualified.
    pub fn generate_plan(
        &self,
        _patient_id: &str,
        _targets: &[TranscranialTargetVolume],
        _transducer_spec: &TranscranialTransducerSpecification,
    ) -> KwaversResult<TranscranialTreatmentPlan> {
        Err(KwaversError::FeatureNotAvailable(
            "Quantitative CT treatment planning requires a qualified heterogeneous acoustic and thermal backend; use prepare_acoustic_plan for research".into(),
        ))
    }

    /// Generate a research-only approximate treatment plan for target volumes.
    ///
    /// The current forward field uses homogeneous spherical waves; it does not
    /// model heterogeneous skull transmission or provide clinical validation.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn generate_research_plan(
        &self,
        patient_id: &str,
        targets: &[TranscranialTargetVolume],
        transducer_spec: &TranscranialTransducerSpecification,
    ) -> KwaversResult<TranscranialTreatmentPlan> {
        info!("Generating tFUS treatment plan for patient: {}", patient_id);
        info!("Planning for {} target volumes", targets.len());

        // No heterogeneous forward or thermal calculation is implied here.
        // Step 2: Calculate optimal transducer configuration
        let transducer_setup = self.optimize_transducer_setup(targets, transducer_spec)?;

        // Step 3: Approximate homogeneous field (not heterogeneous skull propagation)
        let acoustic_field = self.simulate_acoustic_field(&transducer_setup)?;

        // Step 4: Calculate thermal response
        let temperature_field =
            Self::calculate_thermal_response(&acoustic_field, transducer_spec.frequency)?;

        // Step 5: Validate safety constraints
        Self::validate_safety(
            &temperature_field,
            &acoustic_field,
            transducer_spec.frequency,
        )?;

        // Step 6: Estimate treatment time
        let treatment_time =
            Self::estimate_treatment_time(targets, &acoustic_field, transducer_spec.frequency);

        Ok(TranscranialTreatmentPlan {
            patient_id: patient_id.to_owned(),
            targets: targets.to_vec(),
            skull_ct: self.skull_ct.clone(),
            transducer_setup,
            acoustic_field,
            temperature_field,
            safety_constraints: TranscranialSafetyConstraints::default(),
            treatment_time,
        })
    }
}
