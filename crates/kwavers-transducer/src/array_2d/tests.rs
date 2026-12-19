use super::array::TransducerArray2D;
use super::types::{ApodizationType, ArrayCurvature, TransducerArray2DConfig};
use aequitas::systems::si::quantities::{Angle, Frequency, Length, Velocity};
use aequitas::systems::si::units::{Degree, Hertz, Meter, MeterPerSecond};
use eunomia::convert::IntegerTarget;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_grid::Grid;
use kwavers_source::Source;
use leto::Array3;

fn create_test_config() -> TransducerArray2DConfig {
    TransducerArray2DConfig {
        number_elements: 16,
        element_width: Length::from_unit::<Meter>(0.3e-3),
        element_length: Length::from_unit::<Meter>(10e-3),
        element_spacing: Length::from_unit::<Meter>(0.5e-3),
        curvature: ArrayCurvature::Flat,
        center_position: [Length::from_unit::<Meter>(0.0); 3],
    }
}

#[test]
fn test_array_creation() {
    let config = create_test_config();
    let array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    assert_eq!(array.num_elements(), 16);
    assert!(array.satisfies_nyquist());
}

#[test]
fn test_focus_and_steering() {
    let config = create_test_config();
    let mut array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    array
        .set_focus_distance(Length::from_unit::<Meter>(20e-3))
        .unwrap();
    array
        .set_steering_angle(Angle::from_unit::<Degree>(10.0))
        .unwrap();

    assert!((array.focus_distance().unwrap().in_unit::<Meter>() - 20e-3).abs() < 1e-10);
    assert!((array.steering_angle().in_unit::<Degree>() - 10.0).abs() < 1e-10);

    let positions = array.element_positions();
    assert_eq!(positions.len(), 16);
    assert!(array.elevation_focus_distance().is_none());
    array.clear_focus_distance();
    assert!(array.focus_distance().is_none());
}

#[test]
fn cylindrical_curvature_preserves_radius_and_sag() {
    let config = TransducerArray2DConfig {
        number_elements: 3,
        element_width: Length::from_unit::<Meter>(0.5e-3),
        element_length: Length::from_unit::<Meter>(2.0e-3),
        element_spacing: Length::from_unit::<Meter>(1.0e-3),
        curvature: ArrayCurvature::Cylindrical {
            radius: Length::from_unit::<Meter>(10.0e-3),
        },
        center_position: [Length::from_unit::<Meter>(0.0); 3],
    };
    let array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    assert_eq!(
        array.curvature().radius().unwrap().in_unit::<Meter>(),
        10.0e-3
    );
    let positions = array.element_positions();
    let sag = positions[0][1].in_unit::<Meter>();
    let expected_sag = 10.0e-3 * (1.0 - (0.001_f64 / 0.01_f64).cos());
    assert!((sag - expected_sag).abs() < 1.0e-15);
}

#[test]
fn curvature_rejects_nonfinite_radius() {
    let config = TransducerArray2DConfig {
        curvature: ArrayCurvature::Cylindrical {
            radius: Length::from_unit::<Meter>(f64::INFINITY),
        },
        ..create_test_config()
    };
    assert!(TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .is_err());
}

#[test]
fn test_apodization() {
    let config = create_test_config();
    let mut array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    array.set_transmit_apodization(ApodizationType::Hanning);
    array.set_receive_apodization(ApodizationType::Hamming);
}

#[test]
fn test_active_elements() {
    let config = create_test_config();
    let mut array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    let mut mask = vec![true; 16];
    for i in (0..16).step_by(2) {
        mask[i] = false;
    }

    array.set_active_elements(&mask).unwrap();

    let active = array.get_active_elements();
    assert_eq!(active.len(), 16);
    for i in (0..16).step_by(2) {
        assert!(!active[i]);
    }
}

#[test]
fn test_invalid_config() {
    let config = TransducerArray2DConfig {
        number_elements: 0,
        ..create_test_config()
    };

    assert!(TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .is_err());
}

#[test]
fn test_aperture_calculation() {
    let config = create_test_config();
    let array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    let expected = 15.0 * 0.5e-3 + 0.3e-3;
    assert!((array.aperture_width().in_unit::<Meter>() - expected).abs() < 1e-10);
    let positions = array.element_positions();
    let first = positions[0][0].in_unit::<Meter>();
    let second = positions[1][0].in_unit::<Meter>();
    assert!((second - first - 0.5e-3).abs() < 1e-12);
}

#[test]
fn add_mask_into_accumulates_cached_mask() {
    let config = create_test_config();
    let mut array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();
    let grid = Grid::new(4, 3, 2, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let grid_id = std::ptr::from_ref::<Grid>(&grid) as u64;

    array.cached_grid_id = Some(grid_id);
    array.cached_mask = Some(Array3::from_elem([grid.nx, grid.ny, grid.nz], 2.0));

    let mut mask = Array3::from_elem([grid.nx, grid.ny, grid.nz], 1.0);
    array.add_mask_into(&grid, &mut mask);

    assert_eq!(mask, Array3::from_elem([grid.nx, grid.ny, grid.nz], 3.0));
}

#[test]
fn position_visitor_matches_owned_positions() {
    let config = create_test_config();
    let array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    let mut visited = Vec::new();
    array.for_each_position(&mut |position| visited.push(position));
    assert_eq!(visited, array.positions());
    assert_eq!(visited.len(), 16);
}

fn grid_with_origin(nx: usize, ny: usize, nz: usize, d: f64, origin: [f64; 3]) -> Grid {
    let mut grid = Grid::new(nx, ny, nz, d, d, d).unwrap();
    grid.origin = origin;
    grid
}

/// Voxel index nearest to a physical coordinate, or `None` when it lies
/// outside `[0, len)`. Rounds half away from zero exactly like the
/// rasterizer, converting through `IntegerTarget`/`TryFrom` (no bare `as`).
fn nearest_index(value: f64, origin: f64, spacing: f64, len: usize) -> Option<usize> {
    let rounded = ((value - origin) / spacing).round();
    let index = isize::from_truncated(rounded);
    usize::try_from(index).ok().filter(|&i| i < len)
}

/// Mask value at the voxel nearest to a physical point, or `None` when the
/// point lies outside the grid.
fn nearest_mask_value(mask: &Array3<f64>, grid: &Grid, x: f64, y: f64, z: f64) -> Option<f64> {
    let i = nearest_index(x, grid.origin[0], grid.dx, grid.nx)?;
    let j = nearest_index(y, grid.origin[1], grid.dy, grid.ny)?;
    let k = nearest_index(z, grid.origin[2], grid.dz, grid.nz)?;
    Some(mask[[i, j, k]])
}

/// Value-semantic raster contract (#1644/#1646): every active element center
/// maps to a nonzero mask voxel, an all-active array never rasterizes to
/// zero, and `positions()` reports the full active aperture.
fn assert_active_centers_covered(array: &TransducerArray2D, grid: &Grid) {
    let mask = array.create_mask(grid);
    let active = array.positions();
    assert!(
        !active.is_empty(),
        "coverage setups need at least one active element"
    );
    assert_eq!(
        active.len(),
        array
            .get_active_elements()
            .iter()
            .filter(|&&is_active| is_active)
            .count(),
        "positions() must report the full active aperture"
    );
    for (x, y, z) in &active {
        let value = nearest_mask_value(&mask, grid, *x, *y, *z)
            .expect("active element center must lie inside the test grid");
        assert!(
            value > 0.0,
            "active center ({x:.6e},{y:.6e},{z:.6e}) has zero mask"
        );
    }
    assert!(
        mask.iter().any(|&value| value > 0.0),
        "all-active array must not rasterize to an all-zero mask"
    );
}

fn flat_config(
    number_elements: usize,
    element_width: f64,
    element_length: f64,
    element_spacing: f64,
) -> TransducerArray2DConfig {
    TransducerArray2DConfig {
        number_elements,
        element_width: Length::from_unit::<Meter>(element_width),
        element_length: Length::from_unit::<Meter>(element_length),
        element_spacing: Length::from_unit::<Meter>(element_spacing),
        curvature: ArrayCurvature::Flat,
        center_position: [Length::from_unit::<Meter>(0.0); 3],
    }
}

fn build_array(config: TransducerArray2DConfig) -> TransducerArray2D {
    TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap()
}

#[test]
fn flat_subdx_elements_cover_centers_issue_1646() {
    // Exact #1646 reproduction: 2 flat sub-dx elements on a shifted grid.
    let array = build_array(flat_config(2, 0.5e-3, 0.5e-3, 1.0e-3));
    let grid = grid_with_origin(5, 5, 5, 1.0e-3, [-1.0e-3, -0.24e-3, -0.24e-3]);
    assert_active_centers_covered(&array, &grid);
}

#[test]
fn curved_array_covers_centers_issue_1644() {
    // Exact #1644 reproduction: 3 elements, cylindrical radius 2 mm.
    let array = build_array(TransducerArray2DConfig {
        number_elements: 3,
        element_width: Length::from_unit::<Meter>(0.5e-3),
        element_length: Length::from_unit::<Meter>(2.0e-3),
        element_spacing: Length::from_unit::<Meter>(0.5e-3),
        curvature: ArrayCurvature::Cylindrical {
            radius: Length::from_unit::<Meter>(2.0e-3),
        },
        center_position: [Length::from_unit::<Meter>(0.0); 3],
    });
    let grid = grid_with_origin(21, 21, 21, 1.0e-3, [-1.0e-3, -0.2e-3, -0.2e-3]);
    assert_active_centers_covered(&array, &grid);
}

#[test]
fn center_coverage_sweep_flat_curved_origins_widths_counts() {
    // #1644/#1646 acceptance sweep: flat and curved arrays, element widths
    // below and above the grid spacing, even and odd element counts, and
    // aligned plus shifted origins.
    let curvatures = [
        ArrayCurvature::Flat,
        ArrayCurvature::Cylindrical {
            radius: Length::from_unit::<Meter>(2.0e-3),
        },
        ArrayCurvature::Cylindrical {
            radius: Length::from_unit::<Meter>(10.0e-3),
        },
    ];
    let origins = [[0.0, 0.0, 0.0], [0.33e-3, -0.17e-3, 0.11e-3]];
    let grid = grid_with_origin(12, 6, 6, 1.0e-3, [-6.0e-3, -0.5e-3, -1.5e-3]);
    for &number_elements in &[1usize, 2, 3, 4, 5] {
        for &width in &[0.3e-3, 0.5e-3, 1.5e-3] {
            for curvature in &curvatures {
                for origin in &origins {
                    let array = build_array(TransducerArray2DConfig {
                        number_elements,
                        element_width: Length::from_unit::<Meter>(width),
                        element_length: Length::from_unit::<Meter>(1.5e-3),
                        element_spacing: Length::from_unit::<Meter>(1.5e-3),
                        curvature: *curvature,
                        center_position: origin.map(Length::from_unit::<Meter>),
                    });
                    assert_active_centers_covered(&array, &grid);
                }
            }
        }
    }
}

#[test]
fn position_visitor_tracks_active_element_mask() {
    let config = create_test_config();
    let mut array = TransducerArray2D::new(
        config,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();

    let mut mask = vec![true; 16];
    for i in (0..16).step_by(2) {
        mask[i] = false;
    }
    array.set_active_elements(&mask).unwrap();

    let mut visited = Vec::new();
    array.for_each_position(&mut |position| visited.push(position));
    assert_eq!(visited, array.positions());
    assert_eq!(visited.len(), 8);
}

#[test]
fn rejects_nonrepresentable_aperture_width_issue_1629() {
    let overflow = TransducerArray2DConfig {
        number_elements: 2,
        element_width: Length::from_unit::<Meter>(1.0e308),
        element_length: Length::from_unit::<Meter>(1.0),
        element_spacing: Length::from_unit::<Meter>(1.0e308),
        curvature: ArrayCurvature::Flat,
        center_position: [Length::from_unit::<Meter>(0.0); 3],
    };
    assert!(overflow.validate().is_err());
    let err = TransducerArray2D::new(
        overflow,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap_err();
    assert!(err.contains("aperture"), "{err}");

    let finite_control = TransducerArray2DConfig {
        number_elements: 2,
        element_width: Length::from_unit::<Meter>(7.5e307),
        element_length: Length::from_unit::<Meter>(1.0),
        element_spacing: Length::from_unit::<Meter>(1.0e308),
        curvature: ArrayCurvature::Flat,
        center_position: [Length::from_unit::<Meter>(0.0); 3],
    };
    assert!(finite_control.validate().is_ok());
    let array = TransducerArray2D::new(
        finite_control,
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
        Frequency::from_unit::<Hertz>(MHZ_TO_HZ),
    )
    .unwrap();
    assert!((array.aperture_width().in_unit::<Meter>() - 1.75e308).abs() <= 1.0e293);
}
