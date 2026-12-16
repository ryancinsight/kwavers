use super::*;
use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Length, Pressure, Time};
use aequitas::systems::si::units::{Hertz, Meter, Pascal, Radian, Second, SquareMeter};
use kwavers_core::constants::numerical::{FOUR_PI, MHZ_TO_HZ, MPA_TO_PA, TWO_PI};
use kwavers_core::error::KwaversError;
use kwavers_grid::Grid;

fn length(value: f64) -> Length<f64> {
    Length::from_unit::<Meter>(value)
}

fn point(values: [f64; 3]) -> [Length<f64>; 3] {
    values.map(length)
}

fn raw_point(values: [Length<f64>; 3]) -> [f64; 3] {
    values.map(|value| value.in_unit::<Meter>())
}

fn frequency(value: f64) -> Frequency<f64> {
    Frequency::from_unit::<Hertz>(value)
}

fn pressure(value: f64) -> Pressure<f64> {
    Pressure::from_unit::<Pascal>(value)
}

fn angle(value: f64) -> Angle<f64> {
    Angle::from_unit::<Radian>(value)
}

fn time(value: f64) -> Time<f64> {
    Time::from_unit::<Second>(value)
}

#[test]
fn bowl_layout_uses_canonical_equal_area_cap() {
    let element_size = 0.004_f64;
    let radius = 0.08;
    let diameter = 0.04;
    let center = [0.01, -0.02, 0.003];
    let focus = [0.01, -0.02, 0.083];
    let config = BowlConfig {
        radius_of_curvature: length(radius),
        diameter: length(diameter),
        center: point(center),
        focus: point(focus),
        frequency: frequency(1.2 * MHZ_TO_HZ),
        amplitude: pressure(7.5e5),
        element_size: Some(length(element_size)),
        ..Default::default()
    };

    let bowl = BowlTransducer::new(config.clone()).unwrap();
    let theta_max = (diameter * 0.5 / radius).asin();
    let expected_area = spherical_cap_area(radius, theta_max);
    let expected_count = (expected_area / element_size.powi(2)).ceil() as usize;

    assert_eq!(bowl.element_positions.len(), expected_count);
    assert_eq!(bowl.element_normals.len(), expected_count);
    assert_eq!(bowl.element_areas.len(), expected_count);

    let summed_area: f64 = bowl
        .element_areas
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();
    assert!((summed_area - expected_area).abs() < 1.0e-14);

    let expected_weight = expected_area / expected_count as f64;
    for ((position, normal), area) in bowl
        .element_positions
        .iter()
        .zip(&bowl.element_normals)
        .zip(&bowl.element_areas)
    {
        let position = raw_point(*position);
        let distance_to_curvature_center = norm3(sub3(focus, position));
        let normal_norm = norm3(*normal);
        let reconstructed_focus = add3(position, scale3(*normal, radius));

        assert!((distance_to_curvature_center - radius).abs() < 1.0e-12);
        assert!((normal_norm - 1.0).abs() < 1.0e-12);
        assert!((reconstructed_focus[0] - focus[0]).abs() < 1.0e-12);
        assert!((reconstructed_focus[1] - focus[1]).abs() < 1.0e-12);
        assert!((reconstructed_focus[2] - focus[2]).abs() < 1.0e-12);
        assert!((area.in_unit::<SquareMeter>() - expected_weight).abs() < 1.0e-14);
    }
}

#[test]
fn bowl_element_size_controls_layout_count() {
    let coarse = BowlTransducer::new(BowlConfig {
        radius_of_curvature: length(0.07),
        diameter: length(0.035),
        element_size: Some(length(0.006)),
        ..Default::default()
    })
    .unwrap();
    let fine = BowlTransducer::new(BowlConfig {
        radius_of_curvature: length(0.07),
        diameter: length(0.035),
        element_size: Some(length(0.003)),
        ..Default::default()
    })
    .unwrap();

    let coarse_area: f64 = coarse
        .element_areas
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();
    let fine_area: f64 = fine
        .element_areas
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();

    assert!(fine.element_positions.len() > coarse.element_positions.len());
    assert!((fine_area - coarse_area).abs() < 1.0e-14);
}

#[test]
fn bowl_explicit_element_count_controls_layout_count() {
    let config = BowlConfig {
        radius_of_curvature: length(0.16),
        diameter: length(0.16),
        center: point([0.0, 0.0, -0.16]),
        focus: point([0.0, 0.0, 0.0]),
        frequency: frequency(650.0e3),
        amplitude: pressure(MPA_TO_PA),
        ..Default::default()
    };

    let bowl = BowlTransducer::with_element_count(config.clone(), 1024).unwrap();
    let theta_max = (0.16_f64 * 0.5 / 0.16).asin();
    let expected_area = spherical_cap_area(0.16, theta_max);
    let summed_area: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();

    assert_eq!(bowl.element_count(), 1024);
    assert_eq!(bowl.element_positions().len(), 1024);
    assert_eq!(bowl.element_normals().len(), 1024);
    assert_eq!(bowl.element_areas().len(), 1024);
    assert!((summed_area - expected_area).abs() < 1.0e-14);
}

#[test]
fn explicit_element_count_owns_discretization_option() {
    let config = BowlConfig {
        element_size: Some(length(0.0)),
        ..Default::default()
    };

    let bowl = BowlTransducer::with_element_count(config, 32).unwrap();

    assert_eq!(bowl.element_count(), 32);
}

#[test]
fn bowl_source_uses_axis_specific_grid_spacing_and_origin() {
    let config = BowlConfig {
        radius_of_curvature: length(0.08),
        diameter: length(0.04),
        center: point([0.0, 0.0, -0.08]),
        focus: point([0.0, 0.0, 0.0]),
        frequency: frequency(1.25 * MHZ_TO_HZ),
        amplitude: pressure(4.0e5),
        phase: angle(0.31),
        apply_directivity: false,
        ..Default::default()
    };
    let bowl = BowlTransducer::with_element_count(config.clone(), 1).unwrap();
    let mut grid = Grid::new(3, 4, 5, 0.001, 0.002, 0.003).unwrap();
    grid.origin = [0.011, -0.017, 0.023];

    let time_s = 0.37e-6;
    let source = bowl.generate_source(&grid, time(time_s)).unwrap();
    let omega = TWO_PI * config.frequency.in_unit::<Hertz>();
    let firing_delay = bowl.firing_delays()[0].in_unit::<Second>();
    let element_position = raw_point(bowl.element_positions()[0]);
    let element_area = bowl.element_areas()[0].in_unit::<SquareMeter>();

    for ix in 0..grid.nx {
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                let point = [
                    (ix as f64).mul_add(grid.dx, grid.origin[0]),
                    (iy as f64).mul_add(grid.dy, grid.origin[1]),
                    (iz as f64).mul_add(grid.dz, grid.origin[2]),
                ];
                let distance = (point[2] - element_position[2])
                    .mul_add(
                        point[2] - element_position[2],
                        (point[1] - element_position[1]).mul_add(
                            point[1] - element_position[1],
                            (point[0] - element_position[0]).powi(2),
                        ),
                    )
                    .sqrt();
                // Retarded to the field point (#1349).
                let phase = omega.mul_add(
                    time_s - firing_delay - distance / SOUND_SPEED_WATER,
                    config.phase.in_unit::<Radian>(),
                );
                let expected = if distance > 0.0 {
                    config.amplitude.in_unit::<Pascal>() * element_area * phase.sin()
                        / (FOUR_PI * distance)
                } else {
                    0.0
                };

                assert!(
                    (source[[ix, iy, iz]] - expected).abs() < expected.abs().max(1.0) * 1.0e-12,
                    "source[{ix},{iy},{iz}] = {}, expected {expected}",
                    source[[ix, iy, iz]]
                );
            }
        }
    }
}

#[test]
fn hemispherical_preset_generates_source_domain_fixed_count_layout() {
    let config = BowlConfig::hemispherical(
        point([0.0, 0.0, 0.16]),
        point([0.0, 0.0, 0.0]),
        frequency(650.0e3),
        pressure(MPA_TO_PA),
    );

    assert!((config.radius_of_curvature.in_unit::<Meter>() - 0.16).abs() < 1.0e-12);
    assert!((config.diameter.in_unit::<Meter>() - 0.32).abs() < 1.0e-12);

    let bowl = BowlTransducer::with_element_count(config, 1024).unwrap();
    let summed_area: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();
    let expected_hemisphere_area = TWO_PI * 0.16_f64.powi(2);

    assert_eq!(bowl.element_count(), 1024);
    assert!((summed_area - expected_hemisphere_area).abs() < 1.0e-14);
    for position in bowl.element_positions() {
        assert!(position[2].in_unit::<Meter>() >= -1.0e-12);
    }
}

#[test]
fn axis_reference_preset_preserves_focus_axis_and_explicit_radius() {
    let axis_reference = [0.04, -0.02, 0.03];
    let focus = [-0.02, 0.01, 0.05];
    let radius = 0.135;
    let theta_min = 0.20_f64;
    let theta_max = 0.90_f64;
    let axis_unit = normalize3(sub3(focus, axis_reference)).unwrap();
    let expected_vertex = sub3(focus, scale3(axis_unit, radius));

    // Aperture chord at theta_max = 0.90 rad: 2 R sin(theta_max).
    let aperture_diameter = 2.0 * radius * theta_max.sin();
    let config = BowlConfig::from_axis_reference_focus(
        point(axis_reference),
        point(focus),
        length(radius),
        length(aperture_diameter),
        frequency(750.0e3),
        pressure(2.5e5),
    )
    .unwrap();

    assert!((config.radius_of_curvature.in_unit::<Meter>() - radius).abs() < 1.0e-14);
    assert_eq!(raw_point(config.focus), focus);
    assert_eq!(config.frequency.in_unit::<Hertz>(), 750.0e3);
    assert_eq!(config.amplitude.in_unit::<Pascal>(), 2.5e5);
    for (actual, expected) in raw_point(config.center).into_iter().zip(expected_vertex) {
        assert!((actual - expected).abs() < 1.0e-14);
    }

    let bowl =
        BowlTransducer::with_polar_bounds(config, angle(theta_min), angle(theta_max), 96).unwrap();
    let summed_area: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();
    let expected_area = TWO_PI * radius.powi(2) * (theta_min.cos() - theta_max.cos());

    assert!((summed_area - expected_area).abs() < 1.0e-14);
    for position in bowl.element_positions() {
        let focus_to_element = sub3(focus, raw_point(*position));
        let distance_to_focus = norm3(focus_to_element);
        let axis_projection = axis_unit[0].mul_add(
            focus_to_element[0],
            axis_unit[1].mul_add(focus_to_element[1], axis_unit[2] * focus_to_element[2]),
        ) / radius;

        assert!((distance_to_focus - radius).abs() < 1.0e-12);
        assert!(axis_projection <= theta_min.cos() + 1.0e-12);
        assert!(axis_projection >= theta_max.cos() - 1.0e-12);
    }
}

#[test]
fn focus_axis_preset_preserves_axis_radius_and_explicit_aperture() {
    let focus = [0.02, -0.01, 0.03];
    let axis = [0.0, 0.0, -2.0];
    let radius = 0.150;
    let aperture_diameter = 2.0 * radius;
    let theta_min = 0.22_f64;
    let theta_max = 1.18_f64;

    let config = BowlConfig::from_focus_axis(
        point(focus),
        axis,
        length(radius),
        length(aperture_diameter),
        frequency(650.0e3),
        pressure(1.5e5),
    )
    .unwrap();

    assert_eq!(raw_point(config.focus), focus);
    assert_eq!(
        raw_point(config.center),
        [focus[0], focus[1], focus[2] + radius]
    );
    assert!((config.radius_of_curvature.in_unit::<Meter>() - radius).abs() < 1.0e-14);
    assert!((config.diameter.in_unit::<Meter>() - aperture_diameter).abs() < 1.0e-14);

    let bowl =
        BowlTransducer::with_polar_bounds(config, angle(theta_min), angle(theta_max), 128).unwrap();
    let expected_area = TWO_PI * radius.powi(2) * (theta_min.cos() - theta_max.cos());
    let summed_area: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();

    assert_eq!(bowl.element_count(), 128);
    assert!((summed_area - expected_area).abs() < 1.0e-14);
    for position in bowl.element_positions() {
        let position = raw_point(*position);
        let focus_to_element = sub3(position, focus);
        let distance_to_focus = norm3(focus_to_element);
        let normalized_z = (position[2] - focus[2]) / radius;

        assert!((distance_to_focus - radius).abs() < 1.0e-12);
        assert!(normalized_z <= theta_min.cos() + 1.0e-12);
        assert!(normalized_z >= theta_max.cos() - 1.0e-12);
    }
}

#[test]
fn axis_reference_preset_rejects_degenerate_axis() {
    let error = BowlConfig::from_axis_reference_focus(
        point([0.0, 0.0, 0.0]),
        point([0.0, 0.0, 0.0]),
        length(0.1),
        length(0.15),
        frequency(500.0e3),
        pressure(1.0e5),
    )
    .unwrap_err();

    assert!(matches!(error, KwaversError::Validation(_)));
}

#[test]
fn focus_axis_preset_rejects_degenerate_axis() {
    let error = BowlConfig::from_focus_axis(
        point([0.0, 0.0, 0.0]),
        [0.0, 0.0, 0.0],
        length(0.1),
        length(0.15),
        frequency(500.0e3),
        pressure(1.0e5),
    )
    .unwrap_err();

    assert!(matches!(error, KwaversError::Validation(_)));
}

#[test]
fn axis_reference_preset_rejects_excessive_aperture_chord() {
    let error = BowlConfig::from_axis_reference_focus(
        point([0.0, 0.0, 0.04]),
        point([0.0, 0.0, 0.0]),
        length(0.1),
        length(0.21),
        frequency(500.0e3),
        pressure(1.0e5),
    )
    .unwrap_err();

    assert!(matches!(error, KwaversError::Validation(_)));
}

#[test]
fn bowl_polar_span_supports_major_cap_beyond_hemisphere() {
    let config = BowlConfig::from_vertex_focus(
        point([0.0, 0.0, 0.16]),
        point([0.0, 0.0, 0.0]),
        length(0.32),
        frequency(650.0e3),
        pressure(MPA_TO_PA),
    );
    let theta_max = 0.58 * std::f64::consts::PI;

    let bowl = BowlTransducer::with_polar_span(config, angle(theta_max), 128).unwrap();
    let summed_area: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();
    let expected_area = TWO_PI * 0.16_f64.powi(2) * (1.0 - theta_max.cos());
    let min_z = bowl
        .element_positions()
        .iter()
        .map(|position| position[2].in_unit::<Meter>())
        .fold(f64::INFINITY, f64::min);
    let max_z = bowl
        .element_positions()
        .iter()
        .map(|position| position[2].in_unit::<Meter>())
        .fold(f64::NEG_INFINITY, f64::max);

    assert_eq!(bowl.element_count(), 128);
    assert!((summed_area - expected_area).abs() < 1.0e-14);
    assert!(min_z < -0.030);
    assert!(max_z > 0.150);
}

#[test]
fn bowl_polar_span_rejects_invalid_angular_domain() {
    let config = BowlConfig::hemispherical(
        point([0.0, 0.0, 0.16]),
        point([0.0, 0.0, 0.0]),
        frequency(650.0e3),
        pressure(MPA_TO_PA),
    );

    assert!(matches!(
        BowlTransducer::with_polar_span(config.clone(), angle(0.0), 128).unwrap_err(),
        KwaversError::Validation(_)
    ));
    assert!(matches!(
        BowlTransducer::with_polar_span(config, angle(std::f64::consts::PI + 1.0e-12), 128,)
            .unwrap_err(),
        KwaversError::Validation(_)
    ));
}

#[test]
fn bowl_polar_bounds_support_annular_cutout_area() {
    let config = BowlConfig::from_vertex_focus(
        point([0.0, 0.0, 0.10]),
        point([0.0, 0.0, 0.0]),
        length(0.20),
        frequency(500.0e3),
        pressure(1.0e5),
    );
    let theta_min = 0.20;
    let theta_max = 0.90;

    let bowl =
        BowlTransducer::with_polar_bounds(config, angle(theta_min), angle(theta_max), 96).unwrap();
    let summed_area: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();
    let expected_area = TWO_PI * 0.10_f64.powi(2) * (theta_min.cos() - theta_max.cos());
    let max_z = bowl
        .element_positions()
        .iter()
        .map(|position| position[2].in_unit::<Meter>())
        .fold(f64::NEG_INFINITY, f64::max);

    assert_eq!(bowl.element_count(), 96);
    assert!((summed_area - expected_area).abs() < 1.0e-14);
    assert!(max_z < 0.10 * theta_min.cos());
}

#[test]
fn bowl_axis_projection_bounds_support_major_cap_area() {
    let config = BowlConfig::from_vertex_focus(
        point([0.0, 0.0, 0.16]),
        point([0.0, 0.0, 0.0]),
        length(0.32),
        frequency(650.0e3),
        pressure(MPA_TO_PA),
    );
    let bowl = BowlTransducer::with_axis_projection_bounds(
        config,
        Dimensionless::from_base(-0.28),
        Dimensionless::from_base(0.98),
        128,
    )
    .unwrap();
    let summed_area: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>())
        .sum();
    let expected_area = TWO_PI * 0.16_f64.powi(2) * (0.98 - -0.28);
    let min_projection = bowl
        .element_positions()
        .iter()
        .map(|position| position[2].in_unit::<Meter>() / 0.16)
        .fold(f64::INFINITY, f64::min);
    let max_projection = bowl
        .element_positions()
        .iter()
        .map(|position| position[2].in_unit::<Meter>() / 0.16)
        .fold(f64::NEG_INFINITY, f64::max);

    assert_eq!(bowl.element_count(), 128);
    assert!((summed_area - expected_area).abs() < 1.0e-14);
    assert!((min_projection + 0.28).abs() < 0.02);
    assert!((max_projection - 0.98).abs() < 0.02);
}

#[test]
fn bowl_axis_projection_bounds_reject_invalid_domain() {
    assert!(matches!(
        BowlAngularBounds::from_axis_projection_bounds(
            Dimensionless::from_base(-1.1),
            Dimensionless::from_base(0.9),
        )
        .unwrap_err(),
        KwaversError::Validation(_)
    ));
    assert!(matches!(
        BowlAngularBounds::from_axis_projection_bounds(
            Dimensionless::from_base(0.5),
            Dimensionless::from_base(0.5),
        )
        .unwrap_err(),
        KwaversError::Validation(_)
    ));
    assert!(matches!(
        BowlAngularBounds::from_axis_projection_bounds(
            Dimensionless::from_base(-0.2),
            Dimensionless::from_base(1.1),
        )
        .unwrap_err(),
        KwaversError::Validation(_)
    ));
}

#[test]
fn bowl_rejects_nonfinite_or_degenerate_domains() {
    let zero_radius = BowlConfig {
        radius_of_curvature: length(0.0),
        ..Default::default()
    };
    assert_validation_error(zero_radius);

    let zero_diameter = BowlConfig {
        diameter: length(0.0),
        ..Default::default()
    };
    assert_validation_error(zero_diameter);

    let mut excessive_diameter = BowlConfig::default();
    excessive_diameter.diameter =
        length(2.0 * excessive_diameter.radius_of_curvature.in_unit::<Meter>() + 1.0e-6);
    assert_validation_error(excessive_diameter);

    let zero_frequency = BowlConfig {
        frequency: frequency(0.0),
        ..Default::default()
    };
    assert_validation_error(zero_frequency);

    let zero_element = BowlConfig {
        element_size: Some(length(0.0)),
        ..Default::default()
    };
    assert_validation_error(zero_element);

    let nonfinite_center = BowlConfig {
        center: point([f64::NAN, 0.0, 0.0]),
        ..Default::default()
    };
    assert_validation_error(nonfinite_center);

    let nonfinite_focus = BowlConfig {
        focus: point([0.0, f64::INFINITY, 0.064]),
        ..Default::default()
    };
    assert_validation_error(nonfinite_focus);

    let mut degenerate_axis = BowlConfig::default();
    degenerate_axis.focus = degenerate_axis.center;
    assert_validation_error(degenerate_axis);

    let zero_count = BowlTransducer::with_element_count(BowlConfig::default(), 0);
    assert!(matches!(
        zero_count.unwrap_err(),
        KwaversError::Validation(_)
    ));
}

fn assert_validation_error(config: BowlConfig) {
    let error = BowlTransducer::new(config).unwrap_err();
    assert!(matches!(error, KwaversError::Validation(_)));
}

/// CLD-9/CLD-10: the discretized bowl must reproduce the O'Neil (1949) analytical
/// focal pressure — not just be self-consistent. At the geometric focus every
/// spherical-cap element is one radius-of-curvature `F` away, so the
/// Rayleigh–Sommerfeld element sum is fully coherent and collapses to
/// `|p(F)|/p₀ = (k/2π)·A_total/F = k·h`, where `h = F − √(F²−a²)` is the cap
/// sagitta (cap area `A_total = 2πF h`). This is the analytical focal gain O'Neil
/// derives via L'Hôpital at `z = F`. (ρ, c cancel in `|p|/p₀`, so no medium dep
/// and no cross-crate call is needed.)
#[test]
fn bowl_focal_gain_matches_oneil_via_rayleigh_sommerfeld() {
    use eunomia::Complex64;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER;

    let f0 = MHZ_TO_HZ; // 1 MHz
    let c = SOUND_SPEED_WATER;
    let config = BowlConfig {
        radius_of_curvature: length(0.064),
        diameter: length(0.04),
        center: point([0.0, 0.0, 0.0]),
        focus: point([0.0, 0.0, 0.064]),
        frequency: frequency(f0),
        amplitude: pressure(MPA_TO_PA),
        ..Default::default()
    };
    // Fine discretization (element ≪ λ = 1.5 mm) for the continuum limit.
    let bowl = BowlTransducer::with_element_count(config.clone(), 4000).unwrap();

    let k = TWO_PI * f0 / c;
    let focus = raw_point(config.focus);
    // Discrete Rayleigh–Sommerfeld sum at the focus: p(F)/p₀ = (k/2π) Σ (A_e/d_e) e^{−j k d_e}.
    let mut acc = Complex64::new(0.0, 0.0);
    for (pos, &area) in bowl
        .element_positions()
        .iter()
        .zip(bowl.element_areas().iter())
    {
        let pos = raw_point(*pos);
        let dx = pos[0] - focus[0];
        let dy = pos[1] - focus[1];
        let dz = pos[2] - focus[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        acc += Complex64::from_polar(area.in_unit::<SquareMeter>() / d, -k * d);
    }
    let gain = (k / TWO_PI) * acc.norm();

    let a = config.diameter.in_unit::<Meter>() / 2.0;
    let big_f = config.radius_of_curvature.in_unit::<Meter>();
    let h = big_f - (big_f * big_f - a * a).sqrt();
    let expected = k * h; // O'Neil focal gain
    assert!(
        (gain - expected).abs() / expected < 0.02,
        "discrete RS focal gain {gain} vs O'Neil k·h {expected}"
    );
}

/// Harmonic amplitude |p| at `point` from two samples a quarter period apart.
fn peak_bowl_pressure(bowl: &BowlTransducer, point: [f64; 3]) -> f64 {
    let omega = TWO_PI * bowl.config.frequency.in_unit::<Hertz>();
    let quarter_period = TWO_PI / omega / 4.0;
    bowl.pressure_at(point, 0.0, omega)
        .hypot(bowl.pressure_at(point, quarter_period, omega))
}

/// The bowl field must focus: with the retarded time `|x − x_i|/c` every
/// element arrives in phase at the centre of curvature, so the focal peak is
/// the coherent sum `A Σ S_i D_i / (4π R)` and far exceeds the face. Before
/// #1349 every element was retarded by the same `|x_focus − x_i|/c`, the
/// field peaked at the bowl face and the focus reached 0.27× the face value.
#[test]
fn bowl_field_focuses_at_the_centre_of_curvature() {
    let radius = 0.064;
    let config = BowlConfig {
        radius_of_curvature: length(radius),
        diameter: length(0.064),
        center: point([0.0, 0.0, 0.0]),
        focus: point([0.0, 0.0, radius]),
        frequency: frequency(MHZ_TO_HZ),
        amplitude: pressure(1.0),
        apply_directivity: false,
        ..Default::default()
    };
    let bowl = BowlTransducer::with_element_count(config, 2000).unwrap();
    for delay in bowl.firing_delays() {
        assert!(delay.in_unit::<Second>().abs() < 1e-15);
    }
    let coherent: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>() / (FOUR_PI * radius))
        .sum();

    let at_focus = peak_bowl_pressure(&bowl, [0.0, 0.0, radius]);
    let near_face = peak_bowl_pressure(&bowl, [0.0, 0.0, 2.0e-3]);
    assert!(
        (at_focus - coherent).abs() < 1e-3 * coherent,
        "focal peak {at_focus} vs coherent sum {coherent}"
    );
    assert!(
        at_focus > 10.0 * near_face,
        "focus {at_focus} vs face {near_face}"
    );
}

/// For a focus off the centre of curvature the farthest element must fire
/// first, so that firing delay plus flight time is the same for every element.
#[test]
fn off_centre_focus_fires_the_farthest_element_first() {
    let mut bowl = BowlTransducer::with_element_count(
        BowlConfig {
            apply_directivity: false,
            ..Default::default()
        },
        64,
    )
    .unwrap();
    let focus = [0.004, 0.0, 0.05];
    bowl.set_focus(point(focus)).unwrap();
    let arrivals: Vec<f64> = bowl
        .element_positions()
        .iter()
        .zip(bowl.firing_delays())
        .map(|(&position, delay)| {
            let p = raw_point(position);
            let d =
                ((p[0] - focus[0]).powi(2) + (p[1] - focus[1]).powi(2) + (p[2] - focus[2]).powi(2))
                    .sqrt();
            delay.in_unit::<Second>() + d / SOUND_SPEED_WATER
        })
        .collect();
    for arrival in &arrivals {
        assert!((arrival - arrivals[0]).abs() < 1e-15);
    }
}
