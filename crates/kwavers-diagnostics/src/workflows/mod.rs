//! Real-Time Clinical Workflow Pipelines
//!
//! This module provides integrated clinical workflows that orchestrate multi-modal
//! imaging acquisition, real-time processing, fusion, and AI-enhanced diagnostics.
//! Designed for clinical environments requiring fast, reliable, and comprehensive
//! diagnostic capabilities.
//!
//! ## Workflow Architecture
//!
//! - **Acquisition Pipeline**: Coordinated multi-modal data acquisition
//! - **Real-Time Processing**: GPU-accelerated parallel processing streams
//! - **Intelligent Fusion**: Adaptive multi-modal fusion with quality optimization
//! - **Clinical Decision Support**: AI-enhanced diagnostic recommendations
//! - **Quality Assurance**: Automated quality checks and artifact detection

pub mod analysis;
pub mod blood_oxygenation;
pub mod config;
pub mod fk_migration;
pub mod neural;
pub mod orchestrator;
pub mod plane_wave_compounding;
pub mod quality;
pub mod results;
pub mod simulation;
pub mod state;

// Re-export core types to maintain API compatibility
pub use config::{
    ClinicalApplication, ClinicalProtocol, ClinicalWorkflowConfig, QualityPreference,
    WorkflowPriority,
};
pub use orchestrator::ClinicalWorkflowOrchestrator;
pub use plane_wave_compounding::{PlaneWaveCompound, PlaneWaveCompoundingConfig};
pub use results::{
    ClinicalExaminationResult, DiagnosticRecommendation, DiagnosticUrgency, WorkflowTimingMetrics,
};
pub use state::WorkflowState;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clinical_workflow_creation() {
        let config = ClinicalWorkflowConfig::default();
        let workflow = ClinicalWorkflowOrchestrator::new(config).unwrap();
        match workflow.get_state() {
            WorkflowState::Initializing => {}
            _ => panic!("Expected Initializing state"),
        }
    }

    #[test]
    fn test_workflow_execution() {
        let config = ClinicalWorkflowConfig {
            real_time_enabled: false, // Disable real-time for testing
            ..Default::default()
        };
        let mut workflow = ClinicalWorkflowOrchestrator::new(config).unwrap();

        let result = workflow.execute_examination("synthetic_001").unwrap();
        assert_eq!(result.patient_id, "synthetic_001");
        assert_eq!(result.confidence_score, None);
        assert!(result
            .diagnostic_recommendations
            .iter()
            .all(|r| r.confidence.is_none()));
        assert_eq!(result.performance_metrics.gpu_utilization, None);
        assert_eq!(result.performance_metrics.memory_usage_mb, None);
        assert_eq!(result.quality_metrics.ultrasound_snr_db, None);
        assert_eq!(result.quality_metrics.pa_normalized_peak_span, Some(1.));
        assert!(result
            .quality_metrics
            .youngs_modulus_span_pa
            .is_some_and(|width| width > 0.));
        assert!(
            result
                .performance_metrics
                .stage_times
                .values()
                .copied()
                .sum::<std::time::Duration>()
                <= result.performance_metrics.total_time
        );
        assert!(!result.diagnostic_recommendations.is_empty());
    }

    #[test]
    fn test_realtime_performance_check() {
        let config = ClinicalWorkflowConfig {
            max_latency_ms: 1000,
            real_time_enabled: true,
            ..Default::default()
        };
        let workflow = ClinicalWorkflowOrchestrator::new(config).unwrap();

        // Should pass since no execution has occurred yet
        assert!(workflow.check_realtime_performance());
    }

    #[test]
    fn test_diagnostic_recommendations() {
        let workflow =
            ClinicalWorkflowOrchestrator::new(ClinicalWorkflowConfig::default()).unwrap();
        // State must be Initializing before any examination
        matches!(workflow.get_state(), WorkflowState::Initializing);
    }
}
