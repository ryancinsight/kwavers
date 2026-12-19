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
    assert!((plate.error.rms_length - 9.513_149e-6).abs() < 1e-10);
    // Hand computation: worst column misses by 10 um; phase is the extra
    // layer traversal replacing water traversal over that thickness:
    // 2*pi*1.5e6*10e-6*|1/2500 - 1/1500| = 0.025133 rad.
    assert!(
        (plate.error.max_phase - 0.025133).abs() < 1e-6,
        "max phase {}",
        plate.error.max_phase
    );
    assert!((plate.error.rms_phase - 0.023_909).abs() < 1e-6);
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

/// Sub-cell rounding magnitudes: h = 0.4 cells stays empty (dz = -0.4 mm;
/// contrast 1/2500 - 1/1500 < 0 gives dphi = +1.005309649 rad), h = 0.6 cells
/// fills one cell (dz = +0.4 mm, dphi = -1.005309649 rad). The report stores
/// unsigned magnitudes.
#[test]
fn sub_cell_rounding_reports_exact_error_magnitudes() {
    let dx = 1.0e-3;
    let mut h = Array2::zeros([2, 1]);
    h[[0, 0]] = 0.4e-3;
    h[[1, 0]] = 0.6e-3;
    let plate = rasterize_height_map(&h, dx, 4, 0.0, &spp_material()).unwrap();
    assert_eq!((0..4).filter(|&k| plate.mask[[0, 0, k]]).count(), 0);
    assert_eq!((0..4).filter(|&k| plate.mask[[1, 0, k]]).count(), 1);
    assert!((plate.error.max_length - 0.4e-3).abs() < 1e-12);
    assert!((plate.error.rms_length - 0.4e-3).abs() < 1e-12);
    // |2*pi*1.5e6*4e-4*(1/2500 - 1/1500)| = 1.005309649 rad.
    assert!((plate.error.max_phase - 1.005309649).abs() < 1e-9);
    assert!((plate.error.rms_phase - 1.005309649).abs() < 1e-9);
}

/// Rectangular off-center map with non-zero base verifies [i, j, k] indexing
/// and propagation of all five layer/background fields (including alpha_power
/// and nonlinearity), plus documented clamping at `nz`.
#[test]
fn rectangular_nonzero_base_fields_and_clamp() {
    let dx = 1.0e-3;
    let mut mat = spp_material();
    mat.layer.nonlinearity = 6.5;
    mat.background.nonlinearity = 5.0;
    let mut h = Array2::zeros([3, 2]);
    h[[2, 1]] = 2.0e-3; // base (1 mm) + 2 mm = 3 cells
    h[[0, 1]] = 5.0e-3; // base (1 mm) + 5 mm = 6 mm -> clamped to nz = 4 (deficit 2 mm)
    let plate = rasterize_height_map(&h, dx, 4, 1.0e-3, &mat).unwrap();
    assert_eq!((0..4).filter(|&k| plate.mask[[0, 0, k]]).count(), 1);
    assert_eq!((0..4).filter(|&k| plate.mask[[2, 1, k]]).count(), 3);
    assert_eq!((0..4).filter(|&k| plate.mask[[0, 1, k]]).count(), 4);
    assert_eq!(plate.fields.alpha_power[[2, 1, 2]], 1.1);
    assert_eq!(plate.fields.alpha_power[[2, 1, 3]], 1.0);
    assert_eq!(plate.fields.nonlinearity[[2, 1, 2]], 6.5);
    assert_eq!(plate.fields.nonlinearity[[2, 1, 3]], 5.0);
    assert!((plate.error.max_length - 2.0e-3).abs() < 1e-12);
    assert!((plate.error.rms_length - (2.0e-3 / 6.0_f64.sqrt())).abs() < 1e-12);
}

/// Invalid dimensions, parameters, heights, and base+height overflow are refused.
#[test]
fn invalid_inputs_are_refused() {
    let h = Array2::zeros([1, 1]);
    let material = spp_material();
    assert!(rasterize_height_map(&h, 0.0, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, -1.0e-3, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, f64::NAN, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, f64::INFINITY, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, 1.0e-3, 0, 0.0, &material).is_err());
    assert!(rasterize_height_map(&Array2::zeros([0, 2]), 1.0e-3, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&Array2::zeros([2, 0]), 1.0e-3, 4, 0.0, &material).is_err());
    assert!(rasterize_height_map(&h, 1.0e-3, 4, -1.0e-3, &material).is_err());
    assert!(rasterize_height_map(&h, 1.0e-3, 4, f64::NAN, &material).is_err());
    let mut neg = Array2::zeros([1, 1]);
    neg[[0, 0]] = -1.0e-3;
    assert!(rasterize_height_map(&neg, 1.0e-3, 4, 0.0, &material).is_err());
    let mut nan = Array2::zeros([1, 1]);
    nan[[0, 0]] = f64::NAN;
    assert!(rasterize_height_map(&nan, 1.0e-3, 4, 0.0, &material).is_err());
    let mut inf = Array2::zeros([1, 1]);
    inf[[0, 0]] = f64::INFINITY;
    assert!(rasterize_height_map(&inf, 1.0e-3, 4, 0.0, &material).is_err());
    let mut huge = Array2::zeros([1, 1]);
    huge[[0, 0]] = f64::MAX;
    assert!(rasterize_height_map(&huge, 1.0e-3, 4, f64::MAX, &material).is_err());
    let no_freq = RasterMaterial {
        frequency_hz: 0.0,
        ..material
    };
    assert!(rasterize_height_map(&h, 1.0e-3, 4, 0.0, &no_freq).is_err());
    let bad_layers = [
        RasterLayer {
            sound_speed: 0.0,
            ..material.layer
        },
        RasterLayer {
            density: 0.0,
            ..material.layer
        },
        RasterLayer {
            alpha0: -0.1,
            ..material.layer
        },
        RasterLayer {
            alpha_power: -1.0,
            ..material.layer
        },
        RasterLayer {
            alpha_power: f64::NAN,
            ..material.layer
        },
        RasterLayer {
            nonlinearity: -0.5,
            ..material.layer
        },
        RasterLayer {
            nonlinearity: f64::INFINITY,
            ..material.layer
        },
    ];
    for layer in bad_layers {
        let bad_layer = RasterMaterial { layer, ..material };
        assert!(rasterize_height_map(&h, 1.0e-3, 4, 0.0, &bad_layer).is_err());
        let bad_bg = RasterMaterial {
            background: layer,
            ..material
        };
        assert!(rasterize_height_map(&h, 1.0e-3, 4, 0.0, &bad_bg).is_err());
    }
}
