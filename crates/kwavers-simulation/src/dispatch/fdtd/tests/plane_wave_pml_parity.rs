//! FDTD vs PSTD plane-wave amplitude parity and transverse-PML invariance (#1512).
//!
//! For the 3D plane-wave fixture used in `tests/test_kwave_comparison.py`
//! (`32^3`, `dx = 0.2 mm`, `f0 = 1 MHz`, `c0 = 1500 m/s`, `rho0 = 1000 kg/m^3`,
//! `CFL = 0.3`, `nt = 150`, source plane at `z = 6`, sensor at `(16, 16, 20)`):
//!
//! - With PML only along the propagation axis (`pml_z = 6`, `pml_xy = 0`), FDTD
//!   matches PSTD to `rms_ratio ≈ 1.0087`, `r ≈ 0.9982`, `L2 ≈ 0.0616` — confirming
//!   there is no source-scaling bug in FDTD (steady-state 4th-order staggered
//!   FD + 2nd-order leapfrog dispersion at 7.5 PPW / CFL 0.3 over 14 dx is only
//!   `c_num/c ≈ 1.00042`, `L2 ≈ 0.0049`; the remaining residual is dominated by
//!   the broadband wavefront transient from the abrupt `t = 0` sine turn-on).
//! - With isotropic `pml = 6`, FDTD is invariant to the transverse CPML (because
//!   `ux = uy = 0` everywhere for a uniform `x-y` plane wave), whereas split-field
//!   PML in PSTD/k-Wave damps `rho_x` and `rho_y` inside `x, y ∈ PML`, creating a
//!   finite aperture whose edge diffraction lowers the on-axis amplitude from
//!   `~100.7 kPa` to `~87.9 kPa` after step ~70 (`rms_ratio ≈ 1.117`).

use super::run as run_fdtd;
use crate::configs::{NonlinearConfig, PmlConfig};
use crate::dispatch::pstd::run as run_pstd;
use crate::dispatch::test_support::request;
use crate::types::SimulationRunRequest;
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_solver::config::SolverType;
use kwavers_source::{GridSource, SourceMode};
use leto::{Array2, Array3};
use std::f64::consts::TAU;

fn error_metrics(reference: &[f64], test: &[f64]) -> (f64, f64, f64) {
    let n = reference.len().min(test.len());
    let ref_s = &reference[..n];
    let tst_s = &test[..n];
    let ref_norm = ref_s.iter().map(|v| v * v).sum::<f64>().sqrt();
    let tst_norm = tst_s.iter().map(|v| v * v).sum::<f64>().sqrt();
    let diff_norm = ref_s
        .iter()
        .zip(tst_s)
        .map(|(r, t)| (t - r) * (t - r))
        .sum::<f64>()
        .sqrt();
    let mean_r = ref_s.iter().sum::<f64>() / n as f64;
    let mean_t = tst_s.iter().sum::<f64>() / n as f64;
    let num: f64 = ref_s
        .iter()
        .zip(tst_s)
        .map(|(r, t)| (r - mean_r) * (t - mean_t))
        .sum();
    let dr: f64 = ref_s
        .iter()
        .map(|r| (r - mean_r).powi(2))
        .sum::<f64>()
        .sqrt();
    let dt_: f64 = tst_s
        .iter()
        .map(|t| (t - mean_t).powi(2))
        .sum::<f64>()
        .sqrt();
    (diff_norm / ref_norm, num / (dr * dt_), tst_norm / ref_norm)
}

fn plane_wave_source(n: usize, src_z: usize, nt: usize, dt: f64, f0: f64, amp: f64) -> GridSource {
    let mut p_mask = Array3::zeros([n, n, n]);
    for i in 0..n {
        for j in 0..n {
            p_mask[[i, j, src_z]] = 1.0;
        }
    }
    let mut p_signal = Array2::zeros([1, nt]);
    for t in 0..nt {
        p_signal[[0, t]] = amp * (TAU * f0 * (t as f64 * dt)).sin();
    }
    GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    }
}

#[test]
fn fdtd_plane_wave_matches_pstd_without_transverse_pml_and_is_cpml_invariant() {
    let n = 32;
    let dx = 0.2e-3;
    let c0 = 1500.0;
    let rho0 = 1000.0;
    let f0 = 1.0e6;
    let amp = 1.0e5;
    let dt = 0.3 * dx / c0;
    let nt = 150;
    let pml_size = 6;

    let grid = Grid::new(n, n, n, dx, dx, dx).expect("valid grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default();
    let source = plane_wave_source(n, pml_size, nt, dt, f0, amp);
    let mut sensor_mask = Array3::from_elem([n, n, n], false);
    sensor_mask[[16, 16, 20]] = true;

    let pml_z_only = PmlConfig {
        size_xyz: Some((0, 0, pml_size)),
        alpha_xyz: Some((0.0, 0.0, 2.0)),
        inside: true,
        ..PmlConfig::default()
    };
    let pml_iso = PmlConfig {
        size: Some(pml_size),
        alpha_xyz: Some((2.0, 2.0, 2.0)),
        inside: true,
        ..PmlConfig::default()
    };

    let pstd_z: Vec<f64> = run_pstd(
        &SimulationRunRequest {
            solver_type: SolverType::PSTD,
            time_steps: nt,
            dt,
            grid_source: source.clone(),
            sensor_mask: Some(sensor_mask.clone()),
            pml: Some(&pml_z_only),
            ..request(&grid, &medium, &nonlinear)
        },
        Vec::new(),
    )
    .expect("pstd z-only PML run")
    .sensor_data
    .iter()
    .copied()
    .collect();

    let fdtd_z: Vec<f64> = run_fdtd(
        &SimulationRunRequest {
            solver_type: SolverType::FDTD,
            time_steps: nt,
            dt,
            grid_source: source.clone(),
            sensor_mask: Some(sensor_mask.clone()),
            pml: Some(&pml_z_only),
            ..request(&grid, &medium, &nonlinear)
        },
        Vec::new(),
    )
    .expect("fdtd z-only PML run")
    .sensor_data
    .iter()
    .copied()
    .collect();

    let pstd_iso: Vec<f64> = run_pstd(
        &SimulationRunRequest {
            solver_type: SolverType::PSTD,
            time_steps: nt,
            dt,
            grid_source: source.clone(),
            sensor_mask: Some(sensor_mask.clone()),
            pml: Some(&pml_iso),
            ..request(&grid, &medium, &nonlinear)
        },
        Vec::new(),
    )
    .expect("pstd isotropic PML run")
    .sensor_data
    .iter()
    .copied()
    .collect();

    let fdtd_iso: Vec<f64> = run_fdtd(
        &SimulationRunRequest {
            solver_type: SolverType::FDTD,
            time_steps: nt,
            dt,
            grid_source: source,
            sensor_mask: Some(sensor_mask),
            pml: Some(&pml_iso),
            ..request(&grid, &medium, &nonlinear)
        },
        Vec::new(),
    )
    .expect("fdtd isotropic PML run")
    .sensor_data
    .iter()
    .copied()
    .collect();

    let (l2, corr, rms_ratio) = error_metrics(&pstd_z, &fdtd_z);
    assert!(
        (0.97..=1.03).contains(&rms_ratio),
        "FDTD vs PSTD (pml_z only) rms_ratio={rms_ratio:.4} outside [0.97, 1.03]"
    );
    assert!(corr > 0.995, "FDTD vs PSTD (pml_z only) corr={corr:.4}");
    assert!(l2 < 0.08, "FDTD vs PSTD (pml_z only) L2={l2:.4}");

    let max_transverse_diff = fdtd_z
        .iter()
        .zip(&fdtd_iso)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_transverse_diff < 1e-6,
        "FDTD plane wave should be invariant to transverse CPML, max diff={max_transverse_diff:.3e} Pa"
    );

    let (pstd_iso_l2, _pstd_iso_corr, pstd_iso_vs_z_rms) = error_metrics(&pstd_z, &pstd_iso);
    assert!(
        (0.85..=0.95).contains(&pstd_iso_vs_z_rms),
        "PSTD isotropic PML should drop in amplitude relative to z-only PML, rms_ratio={pstd_iso_vs_z_rms:.4} outside [0.85, 0.95]"
    );
    assert!(
        pstd_iso_l2 > 0.05,
        "PSTD isotropic vs z-only PML L2={pstd_iso_l2:.4} should show transverse-PML edge wave"
    );

    let (iso_l2, iso_corr, iso_rms_ratio) = error_metrics(&pstd_iso, &fdtd_iso);
    assert!(
        (1.08..=1.16).contains(&iso_rms_ratio),
        "FDTD vs PSTD (isotropic PML) rms_ratio={iso_rms_ratio:.4} outside [1.08, 1.16]"
    );
    assert!(
        iso_corr > 0.98,
        "FDTD vs PSTD (isotropic PML) corr={iso_corr:.4}"
    );
    assert!(
        (0.10..=0.25).contains(&iso_l2),
        "FDTD vs PSTD (isotropic PML) L2={iso_l2:.4} outside [0.10, 0.25]"
    );
}
