use super::*;
use eunomia::FloatElement;

fn spp_material() -> RasterMaterial {
    RasterMaterial {
        layer: RasterLayer {
            sound_speed: 2500.0,
            density: 1200.0,
            alpha0: 0.5,
            alpha_power: 1.1,
            nonlinearity: 0.0,
        },
        background: RasterLayer {
            sound_speed: 1500.0,
            density: 1000.0,
            alpha0: 0.0,
            alpha_power: 1.0,
            nonlinearity: 0.0,
        },
        frequency_hz: 1.5e6,
    }
}

/// SPP vortex audit columns (kwavers#1701): pedestal 0.110 mm staircases to
/// 2 cells (0.100 mm, about -9%), spiral top 0.741 mm to 15 cells
/// (0.750 mm) at dx = 50 um.
#[test]
fn spp_columns_staircase_to_nearest_cell() {
    let dx = 50.0e-6;
    let mut h = Array2::zeros([2, 1]);
    h[[0, 0]] = 0.110e-3;
    h[[1, 0]] = 0.741e-3;
    let plate = rasterize_height_map(&h, dx, 20, 0.0, &spp_material()).unwrap();
    assert_eq!(plate.fields.c0.shape(), [2, 1, 20]);
    let col0 = (0..20).filter(|&k| plate.mask[[0, 0, k]]).count();
    let col1 = (0..20).filter(|&k| plate.mask[[1, 0, k]]).count();
    assert_eq!(col0, 2);
    assert_eq!(col1, 15);
    assert!((f64::from_count(col0) * dx - 0.100e-3).abs() < 1e-12);
    assert!((f64::from_count(col1) * dx - 0.750e-3).abs() < 1e-12);
    let rel = (f64::from_count(col0) * dx - 0.110e-3) / 0.110e-3;
    assert!((rel + 0.0909).abs() < 1e-3, "pedestal rel err {rel}");
    assert_eq!(plate.fields.c0[[0, 0, 0]], 2500.0);
    assert_eq!(plate.fields.c0[[0, 0, 5]], 1500.0);
    assert_eq!(plate.fields.rho0[[1, 0, 14]], 1200.0);
    assert_eq!(plate.fields.rho0[[1, 0, 15]], 1000.0);
    assert_eq!(plate.fields.alpha0[[0, 0, 1]], 0.5);
    assert_eq!(plate.fields.alpha0[[0, 0, 2]], 0.0);
    assert!(plate.error.max_length <= 0.5 * dx + 1e-15);
    assert!(plate.error.rms_length <= plate.error.max_length);
    assert!(plate.error.rms_length > 0.0);
    // Hand computation: worst column misses by 10 um; phase is the extra
    // layer traversal replacing water traversal over that thickness:
    // 2*pi*1.5e6*10e-6*|1/2500 - 1/1500| = 0.025133 rad.
    assert!(
        (plate.error.max_phase - 0.025133).abs() < 1e-6,
        "max phase {}",
        plate.error.max_phase
    );
    assert!(plate.error.rms_phase <= plate.error.max_phase);
}

/// Exactly representable heights report exactly zero error.
#[test]
fn exact_heights_report_zero_error() {
    let dx = 50.0e-6;
    let mut h = Array2::zeros([2, 2]);
    h[[0, 0]] = 0.0;
    h[[0, 1]] = 0.100e-3;
    h[[1, 0]] = 0.200e-3;
    h[[1, 1]] = 0.050e-3;
    let plate = rasterize_height_map(&h, dx, 10, 0.0, &spp_material()).unwrap();
    assert_eq!((0..10).filter(|&k| plate.mask[[0, 0, k]]).count(), 0);
    assert_eq!((0..10).filter(|&k| plate.mask[[0, 1, k]]).count(), 2);
    assert_eq!((0..10).filter(|&k| plate.mask[[1, 0, k]]).count(), 4);
    assert_eq!((0..10).filter(|&k| plate.mask[[1, 1, k]]).count(), 1);
    assert_eq!(plate.error.max_length, 0.0);
    assert_eq!(plate.error.rms_length, 0.0);
    assert_eq!(plate.error.max_phase, 0.0);
    assert_eq!(plate.error.rms_phase, 0.0);
}

/// Sub-cell rounding sets the sign of both errors: h = 0.4 cells stays
/// empty (negative errors), h = 0.6 cells fills one cell (positive).
#[test]
fn sub_cell_rounding_sets_sign_of_both_errors() {
    let dx = 1.0e-3;
    let mut h = Array2::zeros([2, 1]);
    h[[0, 0]] = 0.4e-3;
    h[[1, 0]] = 0.6e-3;
    let plate = rasterize_height_map(&h, dx, 4, 0.0, &spp_material()).unwrap();
    assert_eq!((0..4).filter(|&k| plate.mask[[0, 0, k]]).count(), 0);
    assert_eq!((0..4).filter(|&k| plate.mask[[1, 0, k]]).count(), 1);
    // Length errors are exactly -/+0.4 mm here.
    assert!((plate.error.max_length - 0.4e-3).abs() < 1e-12);
    // Hand computation with the layer/water contrast of spp_material():
    // 2*pi*1.5e6*(+/-4e-4)*(1/2500 - 1/1500) = -/+1.005309649 rad.
    assert!((plate.error.max_phase - 1.005309649).abs() < 1e-9);
    assert!(plate.error.rms_phase <= plate.error.max_phase);
}

/// Degenerate and unphysical inputs are refused, never silently clamped.
#[test]
fn invalid_inputs_are_refused() {
    let h = Array2::zeros([1, 1]);
    let material = spp_material();
    assert!(rasterize_height_map(&h, 0.0, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, -1.0e-3, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, f64::NAN, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, 1.0e-3, 0, 0.0, &material).is_err());
    let mut neg = Array2::zeros([1, 1]);
    neg[[0, 0]] = -1.0e-3;
    assert!(rasterize_height_map(&neg, 1.0e-3, 4, 0.0, &material).is_err());
    let mut nan = Array2::zeros([1, 1]);
    nan[[0, 0]] = f64::NAN;
    assert!(rasterize_height_map(&nan, 1.0e-3, 4, 0.0, &material).is_err());
    let no_freq = RasterMaterial {
        frequency_hz: 0.0,
        ..material
    };
    assert!(rasterize_height_map(&h, 1.0e-3, 4, 0.0, &no_freq).is_err());
    let slow_layer = RasterMaterial {
        layer: RasterLayer {
            sound_speed: 0.0,
            ..material.layer
        },
        ..material
    };
    assert!(rasterize_height_map(&h, 1.0e-3, 4, 0.0, &slow_layer).is_err());
}
