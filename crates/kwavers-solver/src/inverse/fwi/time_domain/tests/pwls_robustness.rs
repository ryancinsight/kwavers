//! The original #1976 FDTD case is a solver progress check only. The
//! approximate adjoint and short budget cannot establish an estimator ranking.

use super::super::{FwiGeometry, FwiProcessor};
use crate::inverse::reconstruction::seismic::DataWeighting;
use crate::inverse::seismic::parameters::{
    FwiParameters, RegularizationParameters, RegularizationWeight,
};
use kwavers_boundary::cpml::CPMLConfig;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_grid::Grid;
use kwavers_source::{GridSource, SourceMode};
use leto::{Array2, Array3};

/// Single-shot transmission problem on a grid that holds the forward model's
/// 10-cell x/z CPML (`ny <= 20` leaves y open). Source, anomaly and receivers
/// sit in the undamped interior, with a quiet window longer than the PWLS
/// noise estimate.
fn build_problem() -> (Grid, FwiGeometry, FwiParameters, Array3<f64>, Array3<f64>) {
    // `axis_limit(n) = (n-2)/2` is 19 and 23, so a requested width of 10 is
    // kept. Interior x is 10..=29 and interior z is 10..=37, leaving the
    // source, anomaly and receiver face several cells clear of the layer.
    let (nx, ny, nz) = (40usize, 8, 48);
    let dx = 1e-3;
    let grid = Grid::new(nx, ny, nz, dx, dx, dx).expect("grid");
    let dims = (nx, ny, nz);
    let c0 = SOUND_SPEED_WATER_SIM;
    let initial = Array3::from_elem(dims, c0);
    let mut truth = initial.clone();
    let (anomaly_x, anomaly_y, anomaly_z) = (20.0, 3.5, 24.0);
    for ([ix, iy, iz], value) in truth
        .indexed_iter_mut()
        .expect("invariant: owned array yields indexed iterator")
    {
        let r2 = (ix as f64 - anomaly_x).powi(2)
            + (iy as f64 - anomaly_y).powi(2)
            + (iz as f64 - anomaly_z).powi(2);
        *value += 60.0 * (-r2 / 3.0).exp();
    }
    // Wide transmission aperture on the interior face ix=26. Down-weighting a
    // minority of bad channels still leaves redundant coverage — the regime in
    // which the CT/MBIR statistical-weighting lesson applies.
    let mut sensor_mask = Array3::from_elem(dims, false);
    for iy in 1..7 {
        for iz in 20..29 {
            sensor_mask[[26, iy, iz]] = true;
        }
    }
    // Time step sized from the model space the inversion explores, not from the
    // background. `validate_time_step` rejects any model whose fastest cell
    // outruns `0.3*dx/(c_max*sqrt(3))`, and `apply_model_constraints` lets the
    // optimizer roam up to 6000 m/s, so a step chosen for the 1500 m/s
    // background leaves the stable region as soon as L-BFGS overshoots. Half the
    // truth model's own bound leaves headroom for excursions to twice the true
    // velocity while keeping the pulse's transit inside `nt` steps (KW-FWI-082).
    // Twelve cells of travel at the CFL used below is about 144 samples, and
    // the 24-sample source wavelet must finish inside the record. The first 20
    // samples stay pre-arrival so the noise window is not signal.
    let nt = 180usize;
    let c_max_truth = truth.iter().copied().fold(0.0_f64, f64::max);
    let dt = 0.5 * 0.3 * dx / (c_max_truth * 3.0_f64.sqrt());
    let mut p_mask = Array3::from_elem(dims, 0.0_f64);
    // Interior source. Mute radius 3 does not cover the anomaly core at ix=20.
    p_mask[[14, 4, 24]] = 1.0;
    let mut p_signal = Array2::zeros((1, nt));
    for t in 0..24 {
        let phase = (t as f64) * 0.35;
        p_signal[[0, t]] = (-phase * phase / 9.0).exp() * (2.0 * phase).sin();
    }
    let source = GridSource {
        p0: None,
        u0: None,
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: SourceMode::Additive,
        u_mask: None,
        u_signal: None,
        u_mode: SourceMode::default(),
        u_tone: None,
    };
    let geometry = FwiGeometry::new(source, sensor_mask);
    let parameters = FwiParameters {
        nt,
        dt,
        frequency: 5e5,
        max_iterations: 8,
        step_size: 50.0,
        tolerance: 1e-6,
        source_mute_radius: 3,
        regularization: RegularizationParameters {
            tikhonov_weight: 0.0,
            tv_weight: RegularizationWeight::OFF,
            directional_tv_weight: RegularizationWeight::OFF,
            directional_tv_adaptive: false,
            smoothness_weight: RegularizationWeight::OFF,
        },
        ..FwiParameters::default()
    };
    (grid, geometry, parameters, truth, initial)
}

#[test]
fn both_estimators_make_progress_on_the_original_fdtd_draw() {
    let (grid, geometry, parameters, truth, initial) = build_problem();
    let (nx, ny, nz) = grid.dimensions();
    let cpml = CPMLConfig::with_per_dimension_thickness(10, 0, 10)
        .resolved([nx, ny, nz])
        .expect("FWI CPML request must fit this grid");
    assert_eq!(
        (
            cpml.per_dimension.x,
            cpml.per_dimension.y,
            cpml.per_dimension.z
        ),
        (10, 0, 10),
        "the forward model must keep the requested 10-cell x/z layer"
    );

    // Clean observed data, then contaminate with heteroscedastic noise.
    let base = FwiProcessor::new(parameters.clone());
    let (clean, _hist) = base
        .forward_model(&truth, &geometry, &grid)
        .expect("observed forward");
    let observed = noisy(&clean, 0x2545_F491_4F6C_DD1D, 0.02, 0.20);

    // Two inversions on identical data; only the weighting differs.
    let plain = FwiProcessor::new(parameters.clone());
    let pwls = FwiProcessor::new(parameters)
        .with_data_weighting(DataWeighting::InverseNoiseVariance { noise_window: 20 });

    let rec_plain = plain
        .invert_lbfgs(&observed, &initial, &geometry, &grid, 6)
        .expect("plain L2 inversion");
    let rec_pwls = pwls
        .invert_lbfgs(&observed, &initial, &geometry, &grid, 6)
        .expect("PWLS inversion");

    // Quantity of interest: mean absolute model error over the **anomaly core**
    // (voxels where the true anomaly contrast exceeds 20 m/s). Averaging over the
    // core rather than a single voxel makes the metric robust to the noise
    // realisation. This is the recovered-contrast accuracy PWLS is designed to
    // protect from the corrupting bad channels.
    let core_mae = |a: &Array3<f64>| -> f64 {
        let c0 = SOUND_SPEED_WATER_SIM;
        let (mut sum, mut n) = (0.0_f64, 0usize);
        for ([ix, iy, iz], &t) in truth.indexed_iter() {
            if t - c0 > 20.0 {
                sum += (a[[ix, iy, iz]] - t).abs();
                n += 1;
            }
        }
        sum / n as f64
    };
    for (processor, model) in [(&plain, &rec_plain), (&pwls, &rec_pwls)] {
        let objective = |m| {
            processor
                .compute_objective(m, &observed, &geometry, &grid)
                .expect("FDTD objective")
        };
        assert!(objective(model) < objective(&initial));
        assert!(core_mae(model) < core_mae(&initial));
    }
}

fn noisy(clean: &Array2<f64>, seed: u64, good: f64, bad: f64) -> Array2<f64> {
    let [n_rx, nt] = clean.shape();
    let rms = (clean.iter().map(|v| v * v).sum::<f64>() / (clean.len()) as f64).sqrt();

    let mut lcg = seed;
    let mut gauss = || {
        // Box–Muller from a deterministic LCG.
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u1 = (((lcg >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u2 = (((lcg >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        (-2.0 * u1.max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    let mut observed = clean.clone();
    let (good_sigma, bad_sigma) = (good * rms, bad * rms);
    for r in 0..n_rx {
        let sigma = if r % 4 == 0 { bad_sigma } else { good_sigma };
        for t in 0..nt {
            observed[[r, t]] += sigma * gauss();
        }
    }
    observed
}
