//! Clinical workflow orchestrator — acquisition, processing, fusion, analysis, reporting.

mod acquisition;

use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

use super::super::analysis::generate_diagnostic_recommendations;
use super::super::config::{
    ClinicalApplication, ClinicalPhotoacousticConfig, ClinicalWorkflowConfig, ElastographyConfig,
};
use super::super::quality::QualityMetrics;
use super::super::results::{
    AcquisitionResult, AnalysisResult, ClinicalExaminationResult, ProcessingResult,
    WorkflowTimingMetrics,
};
use super::super::simulation::{
    generate_realistic_elastography_data, generate_realistic_pa_data, synthetic_pa_peak_projection,
};
use super::super::state::WorkflowState;
use super::monitor::WorkflowPerformanceMonitor;
use crate::photoacoustic::PressureFieldSeries;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_imaging::fusion::{FusedImageResult, FusionConfig};
use kwavers_imaging::ultrasound::elastography::ElasticityMap;
use kwavers_physics::acoustics::imaging::fusion::MultiModalFusion;
use std::time::{Duration, Instant, SystemTime};

/// Real-time clinical workflow orchestrator.
#[derive(Debug)]
pub struct ClinicalWorkflowOrchestrator {
    pub(super) config: ClinicalWorkflowConfig,
    state: WorkflowState,
    fusion_processor: MultiModalFusion,
    performance_monitor: WorkflowPerformanceMonitor,
}

impl ClinicalWorkflowOrchestrator {
    /// Create a new clinical workflow orchestrator.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(config: ClinicalWorkflowConfig) -> KwaversResult<Self> {
        let fusion_config = match config.application {
            ClinicalApplication::Oncology => FusionConfig {
                modality_weights: [
                    ("ultrasound".to_owned(), 0.3),
                    ("photoacoustic".to_owned(), 0.4),
                    ("elastography".to_owned(), 0.3),
                ]
                .into(),
                fusion_method: kwavers_imaging::fusion::ImagingFusionMethod::Probabilistic,
                uncertainty_quantification: true,
                ..Default::default()
            },
            ClinicalApplication::Cardiology => FusionConfig {
                modality_weights: [
                    ("ultrasound".to_owned(), 0.5),
                    ("elastography".to_owned(), 0.5),
                ]
                .into(),
                ..Default::default()
            },
            _ => FusionConfig::default(),
        };

        Ok(Self {
            config,
            state: WorkflowState::Initializing,
            fusion_processor: MultiModalFusion::new(fusion_config),
            performance_monitor: WorkflowPerformanceMonitor::new(),
        })
    }

    /// Execute complete clinical examination workflow.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn execute_examination(
        &mut self,
        patient_id: &str,
    ) -> KwaversResult<ClinicalExaminationResult> {
        let start_time = Instant::now();
        self.performance_monitor.start_monitoring();

        self.state = WorkflowState::Acquiring;
        let acquisition_result = self.acquire_multimodal_data()?;
        self.performance_monitor
            .record_stage("acquisition", acquisition_result.acquisition_time);

        self.state = WorkflowState::Processing;
        let processing_result = self.process_realtime_data(acquisition_result)?;
        self.performance_monitor
            .record_stage("processing", processing_result.processing_time);

        self.state = WorkflowState::Fusing;
        let fusion_start = Instant::now();
        let fused_result = self.fusion_processor.fuse()?;
        self.performance_monitor
            .record_stage("fusion", fusion_start.elapsed());

        self.state = WorkflowState::Analyzing;
        let analysis_start = Instant::now();
        let analysis_result = self.perform_ai_analysis(&fused_result)?;
        self.performance_monitor
            .record_stage("analysis", analysis_start.elapsed());

        self.state = WorkflowState::Reporting;
        let clinical_result = self.generate_clinical_report(
            patient_id,
            fused_result,
            analysis_result,
            processing_result,
            start_time.elapsed(),
        )?;

        self.state = WorkflowState::Completed;
        Ok(clinical_result)
    }

    fn acquire_multimodal_data(&mut self) -> KwaversResult<AcquisitionResult> {
        let acquisition_start = Instant::now();

        let grid = self.acquisition_grid();
        let ultrasound_data = self.acquire_ultrasound_data()?;
        let pa_result = Self::acquire_photoacoustic_data(grid)?;
        let elastography_result = Self::acquire_elastography_data(grid)?;

        let acquisition_time = acquisition_start.elapsed();
        if self.config.real_time_enabled
            && acquisition_time > Duration::from_millis(self.config.max_latency_ms / 3)
        {
            return Err(KwaversError::Validation(
                kwavers_core::error::ValidationError::ConstraintViolation {
                    message: format!(
                        "Acquisition time {}ms exceeds real-time constraint",
                        acquisition_time.as_millis()
                    ),
                },
            ));
        }

        Ok(AcquisitionResult {
            ultrasound_data,
            pa_peak_projection: pa_result,
            elastography_result,
            acquisition_time,
        })
    }

    fn process_realtime_data(
        &mut self,
        acquisition: AcquisitionResult,
    ) -> KwaversResult<ProcessingResult> {
        let processing_start = Instant::now();

        self.fusion_processor
            .register_ultrasound(&acquisition.ultrasound_data)?;
        self.fusion_processor
            .register_photoacoustic(&acquisition.pa_peak_projection)?;
        self.fusion_processor
            .register_elastography(&acquisition.elastography_result)?;

        let quality_metrics = QualityMetrics::measure(
            acquisition.ultrasound_data.iter(),
            acquisition.pa_peak_projection.iter(),
            acquisition.elastography_result.youngs_modulus.iter(),
        );

        let processing_time = processing_start.elapsed();
        if self.config.real_time_enabled
            && processing_time > Duration::from_millis(self.config.max_latency_ms / 3)
        {
            return Err(KwaversError::Validation(
                kwavers_core::error::ValidationError::ConstraintViolation {
                    message: format!(
                        "Processing time {}ms exceeds real-time constraint",
                        processing_time.as_millis()
                    ),
                },
            ));
        }

        Ok(ProcessingResult {
            quality_metrics,
            processing_time,
        })
    }

    fn perform_ai_analysis(
        &self,
        fused_result: &FusedImageResult,
    ) -> KwaversResult<AnalysisResult> {
        let tissue_properties = self
            .fusion_processor
            .extract_tissue_properties(fused_result);

        let recommendations = generate_diagnostic_recommendations(&tissue_properties)?;

        Ok(AnalysisResult {
            tissue_properties,
            recommendations,
            confidence_score: None,
        })
    }

    fn generate_clinical_report(
        &self,
        patient_id: &str,
        fused_result: FusedImageResult,
        analysis: AnalysisResult,
        processing: ProcessingResult,
        total_time: Duration,
    ) -> KwaversResult<ClinicalExaminationResult> {
        let performance_metrics = WorkflowTimingMetrics {
            total_time,
            stage_times: self.performance_monitor.get_stage_times(),
            gpu_utilization: self.performance_monitor.get_gpu_utilization(),
            memory_usage_mb: self.performance_monitor.get_memory_usage(),
            real_time_satisfied: total_time < Duration::from_millis(self.config.max_latency_ms),
        };

        Ok(ClinicalExaminationResult {
            source: super::super::results::WorkflowSource::SyntheticPaPeakProjection,
            patient_id: patient_id.to_owned(),
            timestamp: SystemTime::now(),
            fused_image: fused_result,
            tissue_classification: analysis.tissue_properties,
            diagnostic_recommendations: analysis.recommendations,
            quality_metrics: processing.quality_metrics,
            performance_metrics,
            confidence_score: analysis.confidence_score,
        })
    }

    /// The shared acquisition grid for all modalities.
    ///
    /// Fusion registers modalities through rigid mutual-information
    /// registration (ritk), which requires equally shaped volumes, so the
    /// photoacoustic and elastography generators must run on the same grid
    /// the ultrasound acquisition uses.
    fn acquisition_grid(&self) -> [usize; 3] {
        use super::super::config::QualityPreference;

        match self.config.quality_preference {
            QualityPreference::Quality => [256, 256, 128],
            QualityPreference::Balanced => [128, 128, 64],
            QualityPreference::Speed => [64, 64, 32],
        }
    }

    fn acquire_photoacoustic_data(grid: [usize; 3]) -> KwaversResult<leto::Array3<f64>> {
        let pa_config = ClinicalPhotoacousticConfig {
            _wavelength: 800e-9,
            _optical_energy: 10e-3,
            _absorption_coefficient: 100.0,
            _speed_of_sound: SOUND_SPEED_TISSUE,
            _sampling_frequency: 50.0 * MHZ_TO_HZ,
            _num_detectors: 256,
            _detector_radius: 0.025,
            _center_frequency: 5.0 * MHZ_TO_HZ,
        };

        let (pressure_fields, _) = generate_realistic_pa_data(&pa_config, grid);
        synthetic_pa_peak_projection(PressureFieldSeries::new(pressure_fields)?)
    }

    fn acquire_elastography_data(grid: [usize; 3]) -> KwaversResult<ElasticityMap> {
        let elast_config = ElastographyConfig {
            _excitation_frequency: 100.0,
            _push_duration: 200e-6,
            _track_duration: 10e-3,
            _push_focal_depth: 0.03,
            _track_focal_depth: 0.04,
            _frame_rate: 10.0,
            _num_tracking_beams: 8,
        };

        let (youngs_modulus, shear_modulus, shear_wave_speed) =
            generate_realistic_elastography_data(&elast_config, grid);

        Ok(ElasticityMap {
            youngs_modulus,
            shear_modulus,
            shear_wave_speed,
        })
    }

    /// Get current workflow state.
    #[must_use]
    pub fn get_state(&self) -> WorkflowState {
        self.state.clone()
    }

    /// Check if workflow meets real-time constraints.
    #[must_use]
    pub fn check_realtime_performance(&self) -> bool {
        if !self.config.real_time_enabled {
            return true;
        }
        let total_time = self.performance_monitor.get_total_time();
        total_time < Duration::from_millis(self.config.max_latency_ms)
    }
}

#[test]
fn modality_grids_follow_preference_on_every_backend() {
    use super::super::config::QualityPreference::*;
    for (quality_preference, expected) in [
        (Speed, [64, 64, 32]),
        (Balanced, [128, 128, 64]),
        (Quality, [256, 256, 128]),
    ] {
        let workflow = ClinicalWorkflowOrchestrator::new(ClinicalWorkflowConfig {
            quality_preference,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(workflow.acquisition_grid(), expected);
    }
}
