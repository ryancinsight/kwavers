use super::super::orchestrator::PSTDSolver;
use crate::forward::pstd::config::{AntiAliasingConfig, BoundaryConfig, KSpaceMethod, PSTDConfig};
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::{GridSource, SourceMode};

mod phase_split;

const CPML_REFERENCE_STEP2: f64 = 5.344_360e-1;
const CPML_REFERENCE_STEP3: f64 = 1.127_856e-1;
const CPML_REFERENCE_TOL: f64 = 1e-4;

/// Verify that additive pressure source injection produces correct sign pattern.
///
/// Reference: k-Wave Python numpy diagnostic (`diag_source_injection_numpy.py`) confirms
/// that for a point source at [N/2, N/2, N/2] with N=16:
/// - p[N/2, N/2, N/2] (source point) > 0
/// - p[0, N/2, N/2] (off-source) < 0
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_source_injection_sign_matches_kwave() {
    let n = 16usize;
    let dx = 1e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let dt = 0.3 * dx / c0;
    let src = n / 2;

    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    let mut p_mask = leto::Array3::<f64>::zeros((n, n, n));
    p_mask[[src, src, src]] = 1.0;

    let mut p_signal = leto::Array2::<f64>::zeros((1, 2));
    p_signal[[0, 1]] = 1.0;

    let source = GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    };

    let config = PSTDConfig {
        dt,
        nt: 2,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        ..Default::default()
    };

    let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();

    solver.step_forward().unwrap();
    solver.step_forward().unwrap();

    let p_src = solver.fields.p[[src, src, src]];
    let p_off = solver.fields.p[[0, src, src]];

    assert!(
        p_src > 0.1,
        "p at source [{src},{src},{src}] = {p_src:.6e}, expected ~0.53 Pa (positive)"
    );

    assert!(
        p_off < 0.0,
        "p at [0,{src},{src}] = {p_off:.6e}, expected NEGATIVE (k-Wave: -4.89e-4 Pa). \
         Positive result indicates 3D FFT axis ordering mismatch vs numpy.fftn."
    );
}

/// Verify that free wave propagation does not amplify the injected field.
///
/// Root cause of the 2026-03-27 amplitude bug: Nyquist frequency bin was zeroed in
/// ddx_k_shift_pos/neg operators, which removed ~18% of k-space energy from the
/// velocity/density gradient computation. This caused a 1.64x amplitude amplification
/// per free propagation step. This test guards against that regression.
///
/// Reference values from k-Wave binary (N=16, no PML, signal=[0,1,0]):
///   step 2 (injection): p[8,8,8] = 0.5344 Pa
///   step 3 (free prop): p[8,8,8] = 0.1128 Pa
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_nyquist_not_zeroed_propagation_amplitude() {
    let n = 16usize;
    let dx = 1e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let dt = 0.3 * dx / c0;
    let src = n / 2;

    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    let mut p_mask = leto::Array3::<f64>::zeros((n, n, n));
    p_mask[[src, src, src]] = 1.0;
    let mut p_signal = leto::Array2::<f64>::zeros((1, 4));
    p_signal[[0, 1]] = 1.0;

    let source = GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    };
    let config = PSTDConfig {
        dt,
        nt: 4,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        ..Default::default()
    };

    let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();
    solver.step_forward().unwrap();
    solver.step_forward().unwrap();
    let p_step2 = solver.fields.p[[src, src, src]];
    solver.step_forward().unwrap();
    let p_step3 = solver.fields.p[[src, src, src]];

    assert!(
        (p_step2 - CPML_REFERENCE_STEP2).abs() < CPML_REFERENCE_TOL,
        "step2 p[src] = {p_step2:.6e}, expected {CPML_REFERENCE_STEP2:.6e}"
    );

    assert!(
        (p_step3 - CPML_REFERENCE_STEP3).abs() < CPML_REFERENCE_TOL,
        "step3 p[src] = {p_step3:.6e}, expected {CPML_REFERENCE_STEP3:.6e}"
    );
}

#[test]
fn test_anti_aliasing_filter_attenuates_nyquist_checkerboard() {
    let config = PSTDConfig {
        anti_aliasing: AntiAliasingConfig {
            enabled: true,
            cutoff: 0.8,
            order: 4,
        },
        dt: 1e-8,
        nt: 1,
        ..Default::default()
    };

    let n = 16usize;
    let grid = Grid::new(n, n, n, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let source = GridSource::new_empty();

    let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                solver.fields.p[[i, j, k]] = if (i + j + k).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
            }
        }
    }

    let initial_l2 = solver.fields.p.iter().map(|v| v * v).sum::<f64>().sqrt();
    solver.apply_anti_aliasing_filter().unwrap();
    let filtered_l2 = solver.fields.p.iter().map(|v| v * v).sum::<f64>().sqrt();
    let max_abs = solver.fields.p.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));

    assert!(
        filtered_l2 < 0.01 * initial_l2,
        "Nyquist checkerboard should be strongly attenuated: initial_l2={initial_l2:.6e}, filtered_l2={filtered_l2:.6e}"
    );
    assert!(
        max_abs.is_finite(),
        "filtered pressure contains non-finite values"
    );
    assert_eq!(
        solver.time_step_index, 0,
        "direct filter application must not advance the time step"
    );
}

/// Verify propagation amplitude is correct even when CPML boundary is configured.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_propagation_amplitude_with_cpml_boundary() {
    use kwavers_boundary::cpml::CPMLConfig;
    let n = 16usize;
    let dx = 1e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let dt = 0.3 * dx / c0;
    let src = n / 2;

    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    let mut p_mask = leto::Array3::<f64>::zeros((n, n, n));
    p_mask[[src, src, src]] = 1.0;
    let mut p_signal = leto::Array2::<f64>::zeros((1, 4));
    p_signal[[0, 1]] = 1.0;

    let source = GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    };

    let cpml_config = CPMLConfig::with_thickness(2);
    let config = PSTDConfig {
        dt,
        nt: 4,
        boundary: BoundaryConfig::CPML(cpml_config),
        smooth_sources: false,
        ..Default::default()
    };

    let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();
    solver.step_forward().unwrap();
    solver.step_forward().unwrap();
    let p_step2 = solver.fields.p[[src, src, src]];
    solver.step_forward().unwrap();
    let p_step3 = solver.fields.p[[src, src, src]];

    assert!(
        (p_step2 - CPML_REFERENCE_STEP2).abs() < CPML_REFERENCE_TOL,
        "With CPML: step2 p[src] = {p_step2:.6e}, expected {CPML_REFERENCE_STEP2:.6e}"
    );
    assert!(
        (p_step3 - CPML_REFERENCE_STEP3).abs() < CPML_REFERENCE_TOL,
        "With CPML: step3 p[src] = {p_step3:.6e}, expected {CPML_REFERENCE_STEP3:.6e}"
    );
}

/// Theorem: source_kappa = cos(c·dt·k/2) — half-step leapfrog phase factor.
///
/// k-Wave Python kspaceFirstOrder3D.py line 302:
///   source_kappa = ifftshift(cos(c_ref * k * dt / 2))
///
/// At DC (k=0): cos(0) = 1.0.
/// At k_max (CFL=0.5): cos(π/4) ≈ 0.7071.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_source_kappa_equals_cosine() {
    use std::f64::consts::PI;

    let n = 32usize;
    let dx = 5e-4_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let cfl = 0.5_f64;
    let dt = cfl * dx / c0;
    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::from_minimal(DENSITY_WATER_NOMINAL, c0, &grid);

    let source = kwavers_source::grid_source::GridSource::new_empty();
    let config = PSTDConfig {
        dt,
        nt: 1,
        smooth_sources: false,
        ..Default::default()
    };
    let solver = PSTDSolver::new(config, grid.clone(), &medium, source).unwrap();

    let sc = &solver.source_kappa;

    let dc_val = sc[[0, 0, 0]];
    assert!(
        (dc_val - 1.0).abs() < 1e-12,
        "source_kappa[DC] must be 1.0, got {dc_val}"
    );

    let k_max = PI / dx;
    let arg = 0.5 * c0 * dt * k_max;
    let expected_cos = arg.cos();

    let hi_k_idx = n / 2;
    let hk_val = sc[[hi_k_idx, 0, 0]];
    assert!(
        (hk_val - expected_cos).abs() < 1e-10,
        "source_kappa[{hi_k_idx},0,0]={hk_val} expected cos={expected_cos}"
    );
}

fn pstd_grazing_reflection(pml: usize, sigma_factor: Option<f64>) -> (f64, f64, f64) {
    use kwavers_boundary::cpml::CPMLConfig;
    const NX: usize = 160;
    const UPPER: usize = 32;
    const H_REF: usize = 140;
    const F0: f64 = 1.0e6;
    const C: f64 = 1500.0;
    const RHO: f64 = 1000.0;
    const DX: f64 = C / F0 / 8.0;
    const SX: usize = 20;
    const RX: usize = 130;
    const STEPS: usize = 480;

    let run = |h: usize| -> Vec<f64> {
        let ny = pml + h + UPPER + pml;
        let y0 = pml + h;
        let grid = Grid::new(NX, ny, 1, DX, DX, DX).unwrap();
        let medium = HomogeneousMedium::new(RHO, C, 0.0, 0.0, &grid);

        let width = C / F0 / 2.0;
        let mut p0 = leto::Array3::<f64>::zeros((NX, ny, 1));
        for i in 0..NX {
            for j in 0..ny {
                let dx = (i as f64 - SX as f64) * DX;
                let dy = (j as f64 - y0 as f64) * DX;
                p0[[i, j, 0]] = (-((dx * dx + dy * dy) / (width * width))).exp();
            }
        }
        let source = GridSource {
            p0: Some(p0),
            ..GridSource::new_empty()
        };

        let cpml = CPMLConfig::with_per_dimension_thickness(pml, pml, 0);
        // Exercise the production default against an explicit k-Wave baseline.
        let cpml = if let Some(alpha) = sigma_factor {
            cpml.with_alpha(alpha)
        } else {
            cpml
        };
        let config = PSTDConfig {
            dt: 0.3 * DX / C,
            nt: STEPS + 1,
            boundary: BoundaryConfig::CPML(cpml),
            smooth_sources: false,
            ..Default::default()
        };
        let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();
        let mut trace = Vec::with_capacity(STEPS);
        for _ in 0..STEPS {
            solver.step_forward().unwrap();
            trace.push(solver.fields.p[[RX, y0, 0]]);
        }
        trace
    };

    let peak = |v: &[f64]| v.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    let peak_diff =
        |a: &[f64], b: &[f64]| peak(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>());

    let reference = run(H_REF);
    let test = run(20);
    let farther = run(H_REF - 30);
    (
        peak(&reference),
        peak_diff(&test, &reference),
        peak_diff(&farther, &reference),
    )
}

/// ## Theorem
/// On the k-Wave split-field PSTD path, `sigma_factor = 3` absorbs grazing
/// incidence far better than k-Wave's `pml_alpha` default of 2.
///
/// ## Measured (2026-08-17, 70° incidence, 20-cell PML)
/// 5.89e-8 of the incident peak against 6.87e-6 — a factor of 117. The
/// convolutional FDTD path agrees at the same thickness (6.84e-9 against
/// 4.26e-7, 62×), which is what licensed raising the shared default; see
/// `sigma_factor_three_outperforms_the_kwave_default_at_grazing_incidence`.
///
/// At 10 cells the two paths disagree on the optimum (FDTD 3, PSTD 4), so this
/// asserts at the shipping thickness, where they agree.
#[test]
fn pstd_sigma_factor_three_outperforms_the_kwave_default() {
    let (direct_default, spurious_default, residual_default) =
        pstd_grazing_reflection(20, Some(2.0));
    let (direct_tuned, spurious_tuned, residual_tuned) = pstd_grazing_reflection(20, None);

    // Both references are judged against the *smaller* of the two signals. The
    // tuned configuration is ~100x quieter, so a reference clean enough to
    // resolve the default is not automatically clean enough to resolve it.
    let dirtiest = residual_default.max(residual_tuned);
    assert!(
        dirtiest <= 0.05 * spurious_tuned,
        "reference must resolve the tuned signal: worst residual {dirtiest:.3e}, \
         tuned signal {spurious_tuned:.3e}"
    );
    assert!(
        direct_default > 1e-2,
        "the direct wave must reach the receiver: peak {direct_default:.3e}"
    );

    let ratio_default = spurious_default / direct_default;
    let ratio_tuned = spurious_tuned / direct_tuned;
    assert!(
        ratio_tuned < 0.2 * ratio_default,
        "sigma_factor 3 must beat 2 by >5x on the PSTD path: default {ratio_default:.4e}, \
         tuned {ratio_tuned:.4e} (measured 117x)"
    );
}

/// Steps the Fourier-mode oracle advances.
const FOURIER_MODE_STEPS: usize = 24;

/// Rounding allowance, in units of `f64::EPSILON` at unit amplitude, for one
/// half-spectrum round trip at these volumes: apollo's half pair bounds its
/// per-element round-trip error by `128u` (`real_fft` tests), and the
/// coefficient multiply adds one more rounding.
const ROUND_TRIP_ULPS: f64 = 129.0;

/// The exact k-space leapfrog advances one Fourier mode without dispersion.
///
/// For a homogeneous, source-free medium the scheme is `pⁿ⁺¹ = 2cos θ·pⁿ − pⁿ⁻¹`
/// per wavevector with `θ = c·|k|·Δt`, and the zero-velocity first step is
/// `p¹ = cos θ·p⁰`. That is the Chebyshev recurrence, so `pⁿ = cos(nθ)·p⁰`
/// exactly: a mode `cos(k·x)` must read `cos(k·x)·cos(n·c·|k|·Δt)` after `n`
/// steps. Rounding enters once per step and the recurrence can amplify an
/// error injected at step `m` by at most `n − m` (|sin(nθ)/sin θ| ≤ n), so the
/// accumulated bound is `Σ (n − m) ≤ n²/2` round trips. Run on a depth that is a
/// multiple of four (apollo's real split) and one that is not (its widening
/// fallback).
#[test]
fn full_kspace_advances_a_fourier_mode_exactly() {
    for (nx, ny, nz) in [(16, 12, 8), (12, 10, 10)] {
        let dx = 1e-3_f64;
        let c0 = SOUND_SPEED_WATER_SIM;
        let dt = 0.3 * dx / c0;
        let grid = Grid::new(nx, ny, nz, dx, dx, dx).unwrap();
        let medium = HomogeneousMedium::new(DENSITY_WATER_NOMINAL, c0, 0.0, 0.0, &grid);

        let wavevector = [
            core::f64::consts::TAU * 3.0 / (nx as f64 * dx),
            core::f64::consts::TAU * 2.0 / (ny as f64 * dx),
            core::f64::consts::TAU * 1.0 / (nz as f64 * dx),
        ];
        let k_norm = wavevector.iter().map(|k| k * k).sum::<f64>().sqrt();
        let phase = |i: usize, j: usize, k: usize| {
            (wavevector[0] * i as f64 + wavevector[1] * j as f64 + wavevector[2] * k as f64) * dx
        };
        let mut p0 = leto::Array3::<f64>::zeros((nx, ny, nz));
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    p0[[i, j, k]] = phase(i, j, k).cos();
                }
            }
        }

        let source = GridSource {
            p0: Some(p0),
            ..GridSource::new_empty()
        };
        let config = PSTDConfig {
            dt,
            nt: FOURIER_MODE_STEPS,
            boundary: BoundaryConfig::None,
            kspace_method: KSpaceMethod::KSpaceSecondOrder,
            smooth_sources: false,
            ..Default::default()
        };
        let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();

        for step in 1..=FOURIER_MODE_STEPS {
            solver.step_forward().unwrap();
            let decay = (step as f64 * c0 * k_norm * dt).cos();
            let bound = ROUND_TRIP_ULPS * f64::EPSILON * (step * step) as f64 / 2.0
                + ROUND_TRIP_ULPS * f64::EPSILON;
            let mut worst = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let expected = phase(i, j, k).cos() * decay;
                        worst = worst.max((solver.fields.p[[i, j, k]] - expected).abs());
                    }
                }
            }
            assert!(
                worst <= bound,
                "{nx}x{ny}x{nz} step {step}: |p - cos(k.x) cos(n c |k| dt)| = {worst:e} exceeds {bound:e}"
            );
        }
    }
}

/// A second-order restart must keep `KSpaceLeapfrog.previous`.
///
/// On an 8³ grid, mode 3 and `dt = 8 dx / (36 c)` advance the phase by `π/6`.
/// Two uninterrupted steps scale the mode by `cos(π/3) = 1/2`. Dropping the
/// previous pressure and taking the zero-velocity start again scales it by
/// `cos²(π/6) = 3/4`.
#[test]
fn second_order_checkpoint_keeps_the_leapfrog_previous_pressure() {
    let n = 8usize;
    let dx = 1.0e-3;
    let c0 = SOUND_SPEED_WATER_SIM;
    let dt = 8.0 * dx / (36.0 * c0);
    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(DENSITY_WATER_NOMINAL, c0, 0.0, 0.0, &grid);
    let wave = core::f64::consts::TAU * 3.0 / n as f64;
    let mut p0 = leto::Array3::<f64>::zeros((n, n, n));
    for i in 0..n {
        let sample = (wave * i as f64).cos();
        for j in 0..n {
            for k in 0..n {
                p0[[i, j, k]] = sample;
            }
        }
    }
    let source = |pressure: leto::Array3<f64>| GridSource {
        p0: Some(pressure),
        ..GridSource::new_empty()
    };
    let config = PSTDConfig {
        dt,
        nt: 2,
        boundary: BoundaryConfig::None,
        kspace_method: KSpaceMethod::KSpaceSecondOrder,
        smooth_sources: false,
        ..Default::default()
    };
    let mut continuous = PSTDSolver::new(config.clone(), grid.clone(), &medium, source(p0.clone()))
        .expect("continuous second-order solver");
    continuous.step_forward().unwrap();
    continuous.step_forward().unwrap();

    let path = std::env::temp_dir().join(format!(
        "kwavers-second-order-checkpoint-{}-{}.kwcp",
        std::process::id(),
        n
    ));
    let mut restarted = PSTDSolver::new(config.clone(), grid.clone(), &medium, source(p0.clone()))
        .expect("checkpointed second-order solver");
    restarted
        .run_to_checkpoint(1, &path)
        .expect("save after the first step");
    let mut resumed = PSTDSolver::new(config, grid, &medium, source(p0.clone())).expect("resume");
    resumed
        .run_from_checkpoint(&path, 1)
        .expect("resume the second step");

    let mut worst_match = 0.0_f64;
    let mut worst_half = 0.0_f64;
    let mut worst_three_quarters = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let resumed_p = resumed.fields.p[[i, j, k]];
                worst_match = worst_match.max((resumed_p - continuous.fields.p[[i, j, k]]).abs());
                worst_half = worst_half.max((resumed_p - 0.5 * p0[[i, j, k]]).abs());
                worst_three_quarters =
                    worst_three_quarters.max((resumed_p - 0.75 * p0[[i, j, k]]).abs());
            }
        }
    }
    assert!(
        worst_match <= 1e-12,
        "restarted pressure must match the uninterrupted recurrence, worst {worst_match:e}"
    );
    assert!(
        worst_half < worst_three_quarters,
        "the mode must follow cos(π/3)=1/2 (worst {worst_half:e}), not the forgotten-previous cos²(π/6)=3/4 (worst {worst_three_quarters:e})"
    );
    let _ = std::fs::remove_file(&path);
}

/// First-order checkpoint equivalence does not depend on the leapfrog pressure.
#[test]
fn first_order_checkpoint_matches_an_uninterrupted_run() {
    let n = 8usize;
    let dx = 1.0e-3;
    let c0 = SOUND_SPEED_WATER_SIM;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(DENSITY_WATER_NOMINAL, c0, 0.0, 0.0, &grid);
    let mut p0 = leto::Array3::<f64>::zeros((n, n, n));
    p0[[3, 3, 3]] = 1.0;
    let source = |pressure: leto::Array3<f64>| GridSource {
        p0: Some(pressure),
        ..GridSource::new_empty()
    };
    let config = PSTDConfig {
        dt,
        nt: 4,
        boundary: BoundaryConfig::None,
        kspace_method: KSpaceMethod::KSpaceFirstOrder,
        smooth_sources: false,
        ..Default::default()
    };
    let mut continuous = PSTDSolver::new(config.clone(), grid.clone(), &medium, source(p0.clone()))
        .expect("continuous first-order solver");
    for _ in 0..4 {
        continuous.step_forward().unwrap();
    }
    let path = std::env::temp_dir().join(format!(
        "kwavers-first-order-checkpoint-{}.kwcp",
        std::process::id()
    ));
    let mut restarted = PSTDSolver::new(config.clone(), grid.clone(), &medium, source(p0.clone()))
        .expect("checkpointed first-order solver");
    restarted
        .run_to_checkpoint(2, &path)
        .expect("save the first-order state");
    let mut resumed = PSTDSolver::new(config, grid, &medium, source(p0)).expect("resume");
    resumed
        .run_from_checkpoint(&path, 2)
        .expect("finish the first-order run");
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                assert_eq!(
                    resumed.fields.p[[i, j, k]].to_bits(),
                    continuous.fields.p[[i, j, k]].to_bits()
                );
            }
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn reset_fields_reproduces_fresh_first_order_and_second_order_solves_bit_exact() {
    let n = 8usize;
    let dx = 1.0e-3;
    let c0 = SOUND_SPEED_WATER_SIM;
    let dt = 8.0 * dx / (36.0 * c0);
    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(DENSITY_WATER_NOMINAL, c0, 0.0, 0.0, &grid);
    let wave = core::f64::consts::TAU * 3.0 / n as f64;
    let mut p0 = leto::Array3::<f64>::zeros((n, n, n));
    for i in 0..n {
        let sample = (wave * i as f64).cos();
        for j in 0..n {
            for k in 0..n {
                p0[[i, j, k]] = sample;
            }
        }
    }
    let make_src = || GridSource {
        p0: Some(p0.clone()),
        ..GridSource::new_empty()
    };

    for (method, boundary) in [
        (KSpaceMethod::KSpaceFirstOrder, BoundaryConfig::None),
        (KSpaceMethod::KSpaceSecondOrder, BoundaryConfig::None),
        (
            KSpaceMethod::KSpaceFirstOrder,
            BoundaryConfig::CPML(kwavers_boundary::CPMLConfig::with_thickness(2)),
        ),
    ] {
        let config = PSTDConfig {
            dt,
            nt: 3,
            boundary,
            kspace_method: method,
            smooth_sources: false,
            ..Default::default()
        };
        let mut fresh = PSTDSolver::new(config.clone(), grid.clone(), &medium, make_src())
            .expect("fresh solver");
        let mut reused =
            PSTDSolver::new(config, grid.clone(), &medium, make_src()).expect("reused solver");
        let sensor =
            kwavers_receiver::GridSensorSet::from_points(vec![kwavers_receiver::GridPoint::new(
                n / 2,
                n / 2,
                n / 2,
            )]);
        crate::interface::Solver::add_sensor(&mut fresh, &sensor).unwrap();
        crate::interface::Solver::add_sensor(&mut reused, &sensor).unwrap();

        fresh.step_forward().unwrap();
        fresh.step_forward().unwrap();

        reused.step_forward().unwrap();
        reused.step_forward().unwrap();
        reused.step_forward().unwrap();
        reused.reset_fields();
        assert_eq!(reused.time_step_index, 0);
        assert_eq!(reused.sensor_recorder.recorded_sample_count(), 0);
        reused.fields.p.assign(&p0);
        if method == KSpaceMethod::KSpaceFirstOrder {
            reused.seed_ivp_from_pressure().unwrap();
        }
        reused.step_forward().unwrap();
        reused.step_forward().unwrap();

        assert_eq!(reused.time_step_index, fresh.time_step_index);
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    assert_eq!(
                        reused.fields.p[[i, j, k]].to_bits(),
                        fresh.fields.p[[i, j, k]].to_bits(),
                        "method={method:?} p mismatch at ({i},{j},{k})"
                    );
                    if method == KSpaceMethod::KSpaceFirstOrder {
                        assert_eq!(
                            reused.fields.ux[[i, j, k]].to_bits(),
                            fresh.fields.ux[[i, j, k]].to_bits()
                        );
                        assert_eq!(
                            reused.fields.uy[[i, j, k]].to_bits(),
                            fresh.fields.uy[[i, j, k]].to_bits()
                        );
                        assert_eq!(
                            reused.fields.uz[[i, j, k]].to_bits(),
                            fresh.fields.uz[[i, j, k]].to_bits()
                        );
                        assert_eq!(
                            reused.rhox[[i, j, k]].to_bits(),
                            fresh.rhox[[i, j, k]].to_bits()
                        );
                        assert_eq!(
                            reused.rhoy[[i, j, k]].to_bits(),
                            fresh.rhoy[[i, j, k]].to_bits()
                        );
                        assert_eq!(
                            reused.rhoz[[i, j, k]].to_bits(),
                            fresh.rhoz[[i, j, k]].to_bits()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn apply_pressure_sources_skips_dpx_zero_when_inactive() {
    let n = 8usize;
    let dx = 1e-3;
    let dt = 2e-7;
    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let mut p_mask = leto::Array3::<f64>::zeros((n, n, n));
    p_mask[[2, 2, 2]] = 1.0;
    let p_signal = leto::Array2::from_shape_fn([1, 2], |[_, t]| (t + 1) as f64);
    let src = GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: kwavers_source::SourceMode::Additive,
        ..Default::default()
    };
    let mut solver = PSTDSolver::new(
        PSTDConfig {
            dt,
            nt: 4,
            boundary: BoundaryConfig::None,
            ..Default::default()
        },
        grid,
        &medium,
        src,
    )
    .unwrap();
    solver.source_time_shift_samples = 0;

    // Step past the end of `p_signal` (len = 2): sentinel must stay untouched.
    const SENTINEL: f64 = 123.5;
    solver.dpx.fill(SENTINEL);
    solver.apply_pressure_sources(2, dt).unwrap();
    assert!(
        solver.dpx.iter().all(|&v| v == SENTINEL),
        "dpx must not be zeroed when no pressure source is active"
    );

    // Active step must zero the sentinel before accumulating source values.
    solver.apply_pressure_sources(0, dt).unwrap();
    assert!(
        solver.dpx.iter().all(|&v| v != SENTINEL),
        "dpx must be cleared before injecting an active pressure source"
    );
}

#[test]
fn dirichlet_pressure_source_sets_split_density_pre_eos() {
    let n = 8;
    let dx = 1.0e-3;
    let c0 = 1500.0;
    let rho0 = 1000.0;
    let dt = 0.2 * dx / c0;
    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(rho0, c0, 0.75, 0.0, &grid);

    let mut p_mask = leto::Array3::<f64>::zeros((n, n, n));
    p_mask[[4, 4, 4]] = 1.0;
    let target_p = 12.0;
    let p_signal = leto::Array2::from_elem([1, 4], target_p);
    let src = GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: kwavers_source::SourceMode::Dirichlet,
        ..Default::default()
    };

    let mut solver = PSTDSolver::new(
        PSTDConfig {
            dt,
            nt: 4,
            boundary: BoundaryConfig::None,
            ..Default::default()
        },
        grid,
        &medium,
        src,
    )
    .unwrap();
    solver.source_time_shift_samples = 0;

    // Seed non-zero densities at the source node and verify Dirichlet overrides
    // them to target_p / (3 * c0^2) before EOS.
    solver.rhox[[4, 4, 4]] = 9.0;
    solver.rhoy[[4, 4, 4]] = -5.0;
    solver.rhoz[[4, 4, 4]] = 3.0;
    let expected_rho = target_p / (3.0 * c0 * c0);

    solver.apply_pressure_sources(0, dt).unwrap();
    assert!((solver.rhox[[4, 4, 4]] - expected_rho).abs() < 1e-18);
    assert!((solver.rhoy[[4, 4, 4]] - expected_rho).abs() < 1e-18);
    assert!((solver.rhoz[[4, 4, 4]] - expected_rho).abs() < 1e-18);

    // Non-source neighbor must remain untouched.
    assert_eq!(solver.rhox[[3, 4, 4]], 0.0);
}

mod dynamic_source_amplitude_call_count;
mod velocity_source_kappa;
