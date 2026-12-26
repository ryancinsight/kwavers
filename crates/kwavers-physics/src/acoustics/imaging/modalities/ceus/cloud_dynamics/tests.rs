//! Tests for cloud dynamics

use super::*;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

#[test]
fn test_cloud_initialization() {
    let config = CloudConfig {
        num_bubbles: 100,
        ..Default::default()
    };

    let mut cloud = CloudDynamics::new(config).unwrap();
    cloud.initialize_cloud().unwrap();

    assert_eq!(cloud.bubbles.len(), 100);
    assert!(cloud.bubbles.iter().all(|b| b.active));
}

#[test]
fn test_cloud_simulation() {
    let config = CloudConfig {
        num_bubbles: 10,
        duration: 1e-4,
        ..Default::default()
    };

    let mut cloud = CloudDynamics::new(config).unwrap();
    cloud.initialize_cloud().unwrap();

    let field = IncidentField::plane_wave(100_000.0, MHZ_TO_HZ, [1.0, 0.0, 0.0]);
    cloud.set_incident_field(field);

    let response = cloud.simulate().unwrap();

    assert!(response.time_steps.len() > 1);

    for state in &response.time_steps {
        assert!(!state.bubbles.is_empty());
    }
}

#[test]
fn test_coalescence() {
    let config = CloudConfig {
        num_bubbles: 2,
        coalescence_distance: 1e-6,
        ..Default::default()
    };

    let mut cloud = CloudDynamics::new(config).unwrap();
    cloud.initialize_cloud().unwrap();

    cloud.bubbles[0].position = [0.0, 0.0, 0.0];
    cloud.bubbles[1].position = [0.5e-6, 0.0, 0.0];

    cloud.handle_interactions().unwrap();

    let active_count = cloud.bubbles.iter().filter(|b| b.active).count();
    assert_eq!(active_count, 1);
}

#[test]
fn test_scattered_field_zero_without_incident_field() {
    let config = CloudConfig {
        num_bubbles: 1,
        ..Default::default()
    };
    let mut cloud = CloudDynamics::new(config).unwrap();
    cloud.initialize_cloud().unwrap();

    let field = cloud.calculate_scattered_field(MHZ_TO_HZ).unwrap();
    assert!(field.fundamental.iter().all(|&v| v == 0.0));
}

#[test]
fn test_scattered_field_scales_with_incident_pressure_and_superposes() {
    use crate::acoustics::imaging::modalities::ceus::microbubble::Microbubble;
    use kwavers_core::constants::cavitation::VISCOSITY_WATER;
    use kwavers_core::constants::fundamental::{
        ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM,
    };
    use kwavers_core::constants::numerical::TWO_PI;
    use kwavers_grid::Grid;

    let grid = Grid::new(8, 8, 8, 1e-4, 1e-4, 1e-4).unwrap();
    let bubble = CloudBubble {
        properties: Microbubble::sono_vue(),
        position: [0.0, 0.0, 0.0],
        velocity: [0.0, 0.0, 0.0],
        current_radius: Microbubble::sono_vue().radius_eq,
        id: 0,
        active: true,
    };

    let mut cloud = CloudDynamics::new(CloudConfig {
        num_bubbles: 1,
        ..Default::default()
    })
    .unwrap();
    cloud._grid = Some(grid.clone());
    cloud.bubbles.push(bubble.clone());
    cloud.set_incident_field(IncidentField::plane_wave(
        100_000.0,
        MHZ_TO_HZ,
        [1.0, 0.0, 0.0],
    ));

    let f1 = cloud.calculate_scattered_field(MHZ_TO_HZ).unwrap();
    assert_eq!(f1.fundamental.shape(), [8, 8, 8]);

    // Exact analytical check at voxel (5, 4, 4) -> x = (5 - 4)*1e-4 = 1e-4 m, r = 1e-4 m
    let r_dist = 1e-4_f64;
    let r0 = bubble.current_radius;
    let f0 = bubble
        .properties
        .resonance_frequency(ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL);
    let omega = TWO_PI * MHZ_TO_HZ;
    let omega0 = TWO_PI * f0;
    let eff_visc =
        VISCOSITY_WATER + (bubble.properties.shell_thickness / r0) * bubble.properties.shell_viscosity;
    let delta = 4.0 * eff_visc / (omega0 * DENSITY_WATER_NOMINAL * r0 * r0)
        + omega0 * r0 / SOUND_SPEED_WATER_SIM;
    let big_omega = omega / omega0;
    let f_s = r0 * big_omega * big_omega / (delta * big_omega).hypot(1.0 - big_omega * big_omega);
    let k = TWO_PI * MHZ_TO_HZ / SOUND_SPEED_WATER_SIM;
    let expected = 100_000.0 * (f_s / r_dist) * (k * r_dist).cos();
    let got = f1.fundamental[[5, 4, 4]];
    assert!(
        (got - expected).abs() < 1e-10 * expected.abs().max(1.0),
        "got {got}, expected {expected}"
    );

    // Doubling incident pressure doubles scattered pressure exactly.
    cloud.set_incident_field(IncidentField::plane_wave(
        200_000.0,
        MHZ_TO_HZ,
        [1.0, 0.0, 0.0],
    ));
    let f2 = cloud.calculate_scattered_field(MHZ_TO_HZ).unwrap();
    assert!((f2.fundamental[[5, 4, 4]] - 2.0 * got).abs() < 1e-10 * got.abs().max(1.0));

    // Adding a second identical active bubble doubles the field (no 1/N division).
    let mut b2 = bubble;
    b2.id = 1;
    cloud.bubbles.push(b2);
    let f_two = cloud.calculate_scattered_field(MHZ_TO_HZ).unwrap();
    assert!(
        (f_two.fundamental[[5, 4, 4]] - 2.0 * f2.fundamental[[5, 4, 4]]).abs()
            < 1e-10 * f2.fundamental[[5, 4, 4]].abs().max(1.0)
    );

    // Inactive bubble contributes nothing.
    cloud.bubbles[1].active = false;
    let f_one_active = cloud.calculate_scattered_field(MHZ_TO_HZ).unwrap();
    assert!(
        (f_one_active.fundamental[[5, 4, 4]] - f2.fundamental[[5, 4, 4]]).abs()
            < 1e-12 * f2.fundamental[[5, 4, 4]].abs().max(1.0)
    );
}

#[test]
fn test_scattered_field_rejects_invalid_frequency() {
    let cloud = CloudDynamics::new(CloudConfig::default()).unwrap();
    assert!(cloud.calculate_scattered_field(0.0).is_err());
    assert!(cloud.calculate_scattered_field(-1e6).is_err());
    assert!(cloud.calculate_scattered_field(f64::NAN).is_err());
}
