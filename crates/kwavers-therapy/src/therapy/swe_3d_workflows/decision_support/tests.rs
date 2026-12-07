//! Tests for `Swe3dClinicalDecisionSupport`.

use super::super::statistics::VolumetricStatistics;
use super::classifier::Swe3dClinicalDecisionSupport;
use super::types::FibrosisStage;

#[test]
fn test_liver_fibrosis_classification() {
    let cds = Swe3dClinicalDecisionSupport::default();

    let normal_stats = VolumetricStatistics {
        valid_voxels: 1000,
        mean_modulus: 5500.0,
        std_modulus: 1200.0,
        median_modulus: 5500.0,
        min_modulus: 3000.0,
        max_modulus: 8000.0,
        mean_speed: 1.5,
        mean_confidence: 0.9,
        mean_quality: 0.85,
        volume_coverage: 0.95,
    };

    let classification = cds.classify_liver_fibrosis(&normal_stats);
    match classification.stage {
        Some(FibrosisStage::F0F1) => {}
        _ => panic!("Expected F0F1 for normal liver"),
    }

    let cirrhosis_stats = VolumetricStatistics {
        valid_voxels: 1000,
        mean_modulus: 15000.0,
        std_modulus: 3000.0,
        median_modulus: 15000.0,
        min_modulus: 10000.0,
        max_modulus: 25000.0,
        mean_speed: 2.5,
        mean_confidence: 0.9,
        mean_quality: 0.85,
        volume_coverage: 0.95,
    };

    let classification = cds.classify_liver_fibrosis(&cirrhosis_stats);
    match classification.stage {
        Some(FibrosisStage::F4) => {}
        _ => panic!("Expected F4 for cirrhosis"),
    }
}

/// Issue #1286 regression: the therapy classifier consumes the Bavu-derived
/// shear-modulus boundaries from kwavers-analysis, converting its Young's
/// modulus input via μ = E/3. E = 10 kPa ⇒ μ ≈ 3.33 kPa ⇒ F2 (the previous
/// unsourced [6.5, 8.5, 11.0] set, compared against E directly, staged this
/// F3); a Bavu F4 liver (E = 14 kPa ⇒ μ ≈ 4.67 kPa) stages F4.
#[test]
fn test_liver_fibrosis_uses_bavu_shear_modulus_boundaries() {
    let cds = Swe3dClinicalDecisionSupport::default();

    let stats_for_e_kpa = |e_kpa: f64| VolumetricStatistics {
        valid_voxels: 1000,
        mean_modulus: e_kpa * 1000.0,
        std_modulus: 1000.0,
        median_modulus: e_kpa * 1000.0,
        min_modulus: 3000.0,
        max_modulus: 25000.0,
        mean_speed: 1.8,
        mean_confidence: 0.9,
        mean_quality: 0.85,
        volume_coverage: 0.95,
    };

    match cds.classify_liver_fibrosis(&stats_for_e_kpa(10.0)).stage {
        Some(FibrosisStage::F2) => {}
        other => panic!("Expected F2 for E = 10 kPa (μ ≈ 3.33 kPa), got {other:?}"),
    }
    match cds.classify_liver_fibrosis(&stats_for_e_kpa(14.0)).stage {
        Some(FibrosisStage::F4) => {}
        other => panic!("Expected F4 for E = 14 kPa (μ ≈ 4.67 kPa), got {other:?}"),
    }

    let mut heterogeneous = stats_for_e_kpa(10.0);
    heterogeneous.mean_modulus = 14_000.0;
    let result = cds.classify_liver_fibrosis(&heterogeneous);
    assert_eq!(result.stage, Some(FibrosisStage::F2));
    assert_eq!(result.median_stiffness_kpa, 10.0);
    assert_eq!(result.mean_stiffness_kpa, 14.0);
    heterogeneous.valid_voxels = 0;
    assert_eq!(cds.classify_liver_fibrosis(&heterogeneous).stage, None);
    heterogeneous.valid_voxels = 1;
    heterogeneous.median_modulus = f64::NAN;
    assert_eq!(cds.classify_liver_fibrosis(&heterogeneous).stage, None);
}

#[test]
fn test_breast_lesion_classification() {
    let cds = Swe3dClinicalDecisionSupport::default();

    let benign_stats = VolumetricStatistics {
        valid_voxels: 500,
        mean_modulus: 15000.0,
        std_modulus: 3000.0,
        median_modulus: 15000.0,
        min_modulus: 10000.0,
        max_modulus: 20000.0,
        mean_speed: 2.2,
        mean_confidence: 0.85,
        mean_quality: 0.8,
        volume_coverage: 0.9,
    };

    let classification = cds.classify_breast_lesion(&benign_stats);
    assert_eq!(classification.birads_category, 2);

    let malignant_stats = VolumetricStatistics {
        valid_voxels: 500,
        mean_modulus: 120000.0,
        std_modulus: 20000.0,
        median_modulus: 120000.0,
        min_modulus: 80000.0,
        max_modulus: 160000.0,
        mean_speed: 8.0,
        mean_confidence: 0.85,
        mean_quality: 0.8,
        volume_coverage: 0.9,
    };

    let classification = cds.classify_breast_lesion(&malignant_stats);
    assert_eq!(classification.birads_category, 5);
}

#[test]
fn test_clinical_report_generation() {
    let cds = Swe3dClinicalDecisionSupport::default();

    let stats = VolumetricStatistics {
        valid_voxels: 1500,
        mean_modulus: 8000.0,
        std_modulus: 1500.0,
        median_modulus: 8000.0,
        min_modulus: 5000.0,
        max_modulus: 12000.0,
        mean_speed: 1.8,
        mean_confidence: 0.85,
        mean_quality: 0.82,
        volume_coverage: 0.92,
    };

    let report = cds.generate_report("liver", &stats);

    assert!(report.contains("3D SWE Clinical Report"));
    assert!(report.contains("LIVER"));
    assert!(report.contains("Valid voxels: 1500"));
    assert!(report.contains("Mean Young's modulus: 8.0 kPa"));
    assert!(report.contains("Liver Fibrosis Assessment"));
}
