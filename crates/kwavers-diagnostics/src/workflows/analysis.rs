use super::results::{DiagnosticRecommendation, DiagnosticUrgency};
use kwavers_core::error::KwaversResult;

use leto::Array3;
use std::collections::HashMap;
use std::hash::BuildHasher;
/// Generate diagnostic recommendations.
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn generate_diagnostic_recommendations<S: BuildHasher>(
    tissue_properties: &HashMap<String, Array3<f64>, S>,
) -> KwaversResult<Vec<DiagnosticRecommendation>> {
    let mut recommendations = Vec::new();

    // Advanced multi-parameter diagnostic analysis
    let mut diagnostic_score = 0.0;
    let mut evidence = Vec::new();

    // Tissue classification analysis
    if let Some(classification) = tissue_properties.get("tissue_classification") {
        let high_risk_voxels = classification.iter().filter(|&&x| x >= 2.0).count();
        let moderate_risk_voxels = classification
            .iter()
            .filter(|&&x| (1.0..2.0).contains(&x))
            .count();
        let borderline_voxels = classification
            .iter()
            .filter(|&&x| (0.5..1.0).contains(&x))
            .count();
        let total_voxels = classification.size();

        let high_risk_ratio = high_risk_voxels as f64 / total_voxels as f64;
        let moderate_risk_ratio = moderate_risk_voxels as f64 / total_voxels as f64;

        if high_risk_ratio > 0.05 {
            // >5% high-risk tissue
            diagnostic_score += 30.0;
            evidence.push(format!(
                "{:.1}% high-risk tissue regions detected",
                high_risk_ratio * 100.0
            ));
        } else if moderate_risk_ratio > 0.15 {
            // >15% moderate-risk tissue
            diagnostic_score += 20.0;
            evidence.push(format!(
                "{:.1}% moderate-risk tissue regions detected",
                moderate_risk_ratio * 100.0
            ));
        }

        if borderline_voxels > 0 {
            evidence.push(format!(
                "{} borderline regions require monitoring",
                borderline_voxels
            ));
        }
    }

    // Oxygenation analysis
    if let Some(oxygenation) = tissue_properties.get("oxygenation_index") {
        let low_oxygenation_voxels = oxygenation.iter().filter(|&&x| x < 0.6).count();
        let high_oxygenation_voxels = oxygenation.iter().filter(|&&x| x > 0.9).count();
        let total_voxels = oxygenation.size();

        let hypoxia_ratio = low_oxygenation_voxels as f64 / total_voxels as f64;
        let hyperoxia_ratio = high_oxygenation_voxels as f64 / total_voxels as f64;

        if hypoxia_ratio > 0.2 {
            // >20% hypoxic regions
            diagnostic_score += 25.0;
            evidence.push(format!(
                "{:.1}% hypoxic tissue regions (potential malignancy)",
                hypoxia_ratio * 100.0
            ));
        }

        if hyperoxia_ratio > 0.3 {
            // >30% hyperoxic regions
            diagnostic_score += 10.0;
            evidence.push(format!(
                "{:.1}% hypervascular regions detected",
                hyperoxia_ratio * 100.0
            ));
        }
    }

    // Stiffness analysis
    if let Some(stiffness) = tissue_properties.get("composite_stiffness") {
        let high_stiffness_voxels = stiffness.iter().filter(|&&x| x > 40.0).count(); // >40 kPa
        let total_voxels = stiffness.size();

        let stiff_ratio = high_stiffness_voxels as f64 / total_voxels as f64;
        if stiff_ratio > 0.25 {
            // >25% stiff tissue
            diagnostic_score += 20.0;
            evidence.push(format!(
                "{:.1}% stiff tissue regions (fibrosis/carcinoma)",
                stiff_ratio * 100.0
            ));
        }
    }

    // Generate recommendations based on diagnostic score
    if diagnostic_score >= 40.0 {
        // High suspicion case
        recommendations.push(DiagnosticRecommendation {
            finding: "High suspicion of tissue abnormality requiring immediate attention"
                .to_owned(),
            confidence: None,
            recommendations: vec![
                "Urgent biopsy recommended within 1-2 weeks".to_owned(),
                "Consider MRI or PET-CT for staging".to_owned(),
                "Schedule follow-up imaging within 1 month".to_owned(),
                "Consultation with oncology specialist advised".to_owned(),
                "Consider molecular/genetic testing".to_owned(),
            ],
            urgency: DiagnosticUrgency::Urgent,
            evidence,
        });
    } else if diagnostic_score >= 20.0 {
        // Moderate suspicion case
        recommendations.push(DiagnosticRecommendation {
            finding: "Moderate tissue abnormalities detected - requires monitoring".to_owned(),
            confidence: None,
            recommendations: vec![
                "Biopsy recommended within 4-6 weeks".to_owned(),
                "Schedule follow-up imaging in 3 months".to_owned(),
                "Consider additional molecular imaging".to_owned(),
                "Regular clinical monitoring advised".to_owned(),
            ],
            urgency: DiagnosticUrgency::Urgent,
            evidence,
        });
    } else if diagnostic_score >= 5.0 {
        // Low suspicion case
        recommendations.push(DiagnosticRecommendation {
            finding: "Minor tissue variations detected - low suspicion".to_owned(),
            confidence: None,
            recommendations: vec![
                "Continue routine screening schedule".to_owned(),
                "Annual follow-up imaging recommended".to_owned(),
                "Monitor for any symptom changes".to_owned(),
            ],
            urgency: DiagnosticUrgency::Normal,
            evidence,
        });
    } else {
        // No threshold crossed
        recommendations.push(DiagnosticRecommendation {
            finding: "No synthetic rule threshold crossed".to_owned(),
            confidence: None,
            recommendations: vec![
                "Continue routine screening schedule".to_owned(),
                "Annual follow-up as per standard protocol".to_owned(),
            ],
            urgency: DiagnosticUrgency::Normal,
            evidence,
        });
    }

    Ok(recommendations)
}
