use super::quality::QualityMetrics;
use kwavers_imaging::fusion::FusedImageResult;
use kwavers_imaging::ultrasound::elastography::ElasticityMap;
use leto::Array3;
use std::collections::HashMap;
use std::time::{Duration, SystemTime};

/// Origin of the fused workflow data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowSource {
    SyntheticPaPeakProjection,
}

/// Synthetic workflow output. Recommendations are unvalidated rule outputs.
#[derive(Debug)]
pub struct ClinicalExaminationResult {
    /// Synthetic source and projection method for downstream consumers.
    pub source: WorkflowSource,
    /// Patient identifier
    pub patient_id: String,
    /// Examination timestamp
    pub timestamp: SystemTime,
    /// Fused multi-modal image
    pub fused_image: FusedImageResult,
    /// Tissue classification map
    pub tissue_classification: HashMap<String, Array3<f64>>,
    /// Diagnostic recommendations
    pub diagnostic_recommendations: Vec<DiagnosticRecommendation>,
    /// Quality metrics for each modality
    pub quality_metrics: QualityMetrics,
    /// Processing performance metrics
    pub performance_metrics: WorkflowTimingMetrics,
    /// None until a calibrated confidence provider exists.
    pub confidence_score: Option<f64>,
}

/// Diagnostic recommendation
#[derive(Debug, Clone)]
pub struct DiagnosticRecommendation {
    /// Finding description
    pub finding: String,
    /// Confidence level (0-100)
    pub confidence: Option<f64>,
    /// Recommended follow-up actions
    pub recommendations: Vec<String>,
    /// Urgency level
    pub urgency: DiagnosticUrgency,
    /// Supporting evidence
    pub evidence: Vec<String>,
}

/// Diagnostic urgency levels
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DiagnosticUrgency {
    /// Immediate intervention required
    Critical,
    /// Urgent follow-up needed
    Urgent,
    /// Standard clinical follow-up
    Routine,
    /// No immediate action required
    Normal,
}

/// Performance metrics for clinical workflows
#[derive(Debug, Clone)]
pub struct WorkflowTimingMetrics {
    /// Elapsed through analysis, excluding report assembly
    pub total_time: Duration,
    /// Time per processing stage
    pub stage_times: HashMap<String, Duration>,
    /// GPU utilization percentage
    pub gpu_utilization: Option<f64>,
    /// Memory usage (MB)
    pub memory_usage_mb: Option<f64>,
    /// Real-time constraint satisfaction
    pub real_time_satisfied: bool,
}

/// Acquisition result from multi-modal scanning
#[derive(Debug)]
pub struct AcquisitionResult {
    pub ultrasound_data: Array3<f64>,
    /// Normalized synthetic temporal peak projection. No inverse reconstruction.
    pub pa_peak_projection: Array3<f64>,
    pub elastography_result: ElasticityMap,
    pub acquisition_time: Duration,
}

/// Processing result after real-time processing
#[derive(Debug)]
pub struct ProcessingResult {
    pub quality_metrics: QualityMetrics,
    pub processing_time: Duration,
}

/// AI analysis result
#[derive(Debug)]
pub struct AnalysisResult {
    pub tissue_properties: HashMap<String, Array3<f64>>,
    pub recommendations: Vec<DiagnosticRecommendation>,
    pub confidence_score: Option<f64>,
}
