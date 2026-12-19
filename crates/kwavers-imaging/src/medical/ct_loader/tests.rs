use super::loader::CTImageLoader;
use crate::medical::MedicalImageLoader;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};

#[test]
fn test_ct_loader_creation() {
    let loader = CTImageLoader::new();
    assert!(loader.data().is_none());
    assert!(loader.ct_metadata().is_none());
}

#[test]
fn test_ct_loader_metadata_default() {
    let loader = CTImageLoader::new();
    let metadata = loader.metadata();
    assert_eq!(metadata.dimensions, (0, 0, 0));
    assert_eq!(metadata.modality, "CT");
}

#[test]
fn test_ct_loader_name() {
    let loader = CTImageLoader::new();
    assert_eq!(loader.name(), "CT (NIFTI)");
    assert_eq!(loader.modality(), "CT");
}

/// Positive standard-HU segment of the reference profile: linear from the
/// water anchor at HU 0 to the cortical anchor at HU 1500, then held.
fn cortical_blend(hu: f64, water: f64, cortical: f64) -> f64 {
    let fraction = (hu / 1500.0).clamp(0.0, 1.0);
    water + fraction * (cortical - water)
}

#[test]
fn test_hu_to_sound_speed_bone() {
    // Cortical anchor is exactly 2900 m/s at HU 1500 and is held beyond it.
    // Interior bone (HU 1000) is the same linear blend, so it is slower.
    let c_bone = CTImageLoader::hu_to_sound_speed(1500.0);
    assert!((c_bone - 2900.0).abs() < 1e-9, "cortical speed {c_bone}");
    let c_interior = CTImageLoader::hu_to_sound_speed(1000.0);
    let expected_interior = cortical_blend(1000.0, SOUND_SPEED_WATER_SIM, 2900.0);
    assert!(
        (c_interior - expected_interior).abs() < 1e-9,
        "interior bone speed {c_interior} != {expected_interior}"
    );
    assert!(c_bone > c_interior);
    let c_beyond = CTImageLoader::hu_to_sound_speed(2500.0);
    assert!(
        (c_beyond - c_bone).abs() < 1e-12,
        "HU above the cortical anchor must hold 2900 m/s, got {c_beyond}"
    );
}

#[test]
fn test_hu_to_sound_speed_soft_tissue_is_resolved() {
    // Water is the HU 0 anchor. Muscle (HU 100) is the open-segment blend
    // 1500 + (100/1500)·(2900 − 1500) = 1593.3̇ m/s, distinct from water.
    let c_water = CTImageLoader::hu_to_sound_speed(0.0);
    assert!((c_water - SOUND_SPEED_WATER_SIM).abs() < 1e-12);
    let c_muscle = CTImageLoader::hu_to_sound_speed(100.0);
    let expected = cortical_blend(100.0, SOUND_SPEED_WATER_SIM, 2900.0);
    assert!(
        (c_muscle - expected).abs() < 1e-9,
        "muscle speed {c_muscle} != {expected}"
    );
    assert!(c_muscle > c_water);
}

#[test]
fn test_hu_to_density_bone() {
    // HU 1000 is two thirds of the way from water (1000 kg/m³) to the
    // cortical anchor (2100 kg/m³): 1000 + (2/3)·1100 = 1733.3̇ kg/m³.
    // HU 2000 is past the anchor and holds 2100 kg/m³.
    let rho_bone = CTImageLoader::hu_to_density(1000.0);
    let expected = cortical_blend(1000.0, DENSITY_WATER_NOMINAL, 2100.0);
    assert!(
        (rho_bone - expected).abs() < 1e-9,
        "bone density {rho_bone} != {expected}"
    );
    let rho_cortical = CTImageLoader::hu_to_density(2000.0);
    assert!((rho_cortical - 2100.0).abs() < 1e-12);
    assert!(rho_cortical > rho_bone);
}

#[test]
fn test_hu_to_density_soft_tissue_is_resolved() {
    // Water anchor exact. Muscle (HU 50) is
    // 1000 + (50/1500)·(2100 − 1000) = 1036.6̇ kg/m³, not water.
    let rho_water = CTImageLoader::hu_to_density(0.0);
    assert_eq!(rho_water, DENSITY_WATER_NOMINAL);
    let rho_muscle = CTImageLoader::hu_to_density(50.0);
    let expected = cortical_blend(50.0, DENSITY_WATER_NOMINAL, 2100.0);
    assert!(
        (rho_muscle - expected).abs() < 1e-9,
        "muscle density {rho_muscle} != {expected}"
    );
    assert!(rho_muscle > rho_water);
}

#[test]
fn test_identity_affine_via_metadata() {
    // Unloaded loader returns identity affine via metadata()
    let loader = CTImageLoader::new();
    let affine = loader.metadata().affine;
    assert_eq!(affine[0][0], 1.0);
    assert_eq!(affine[1][1], 1.0);
    assert_eq!(affine[2][2], 1.0);
    assert_eq!(affine[3][3], 1.0);
    assert_eq!(affine[0][1], 0.0);
    assert_eq!(affine[3][0], 0.0);
}
