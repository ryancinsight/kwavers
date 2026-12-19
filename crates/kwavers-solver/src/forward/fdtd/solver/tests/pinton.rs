//! Solver-level tests for the Pinton (2026) components: the DRP
//! derivative path and SPLAT absorption, wired through `FdtdConfig`.
//!
//! The numerical pins for the components themselves live with the
//! components (grid: DRP tables and the A4 trap; medium: SPLAT
//! B1–B4; absorption: fused ≡ unfused and the C4 audit). What is
//! pinned here is the **wiring**: construction guards refuse the
//! combinations the components' regimes exclude, the DRP leapfrog
//! conserves energy like the Taylor one (the adjointness property
//! at solver scale), and a SPLAT-configured solver attenuates a
//! propagating mode at its prescribed power-law rate.

use crate::forward::fdtd::config::{FdtdAbsorption, FdtdConfig, FdtdDerivative, TemporalScheme};
use crate::forward::fdtd::solver::FdtdSolver;
use crate::geometry::SolverGeometry;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;

const DX: f64 = 1.0e-4;
const C0: f64 = 1540.0;
const RHO0: f64 = 1000.0;

fn lossless_medium(grid: &Grid) -> HomogeneousMedium {
    let mut medium = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, grid);
    medium.set_acoustic_properties(0.0, 1.0, 0.0).unwrap();
    medium
}

fn lossy_medium(grid: &Grid) -> HomogeneousMedium {
    let mut medium = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, grid);
    // 0.5 dB/cm at 1 MHz, y = 1.1 — the paper's Sec. 4.4 material
    // family.
    medium.set_acoustic_properties(0.5, 1.1, 0.0).unwrap();
    medium
}

/// DRP construction guards: each excluded combination is refused
/// with an error, not silently degraded to another operator.
#[test]
fn drp_construction_guards() {
    let grid = Grid::new(16, 16, 16, DX, DX, DX).unwrap();
    let medium = lossless_medium(&grid);
    let base = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        dt: 0.2 * DX / C0,
        nt: 10,
        derivative: FdtdDerivative::Drp,
        ..Default::default()
    };
    // The valid combination constructs and installs the operator.
    let solver = FdtdSolver::new(base.clone(), &grid, &medium, GridSource::new_empty()).unwrap();
    let set = solver
        .drp_operator
        .as_ref()
        .expect("valid DRP configuration installs the DRP operator")
        .coefficients();
    assert_eq!(set.dimension(), 3);
    assert!(set.cfl_limit() > 0.0);
    assert!(set.design_ppw().is_finite() && set.design_ppw() > 0.0);
    assert!(set.sbar_max().is_finite() && set.sbar_max() > 0.0);

    // Collocated grid.
    let mut cfg = base.clone();
    cfg.staggered_grid = false;
    assert!(FdtdSolver::new(cfg, &grid, &medium, GridSource::new_empty()).is_err());

    // Cylindrical geometry.
    let mut cfg = base.clone();
    cfg.geometry = SolverGeometry::CylindricalAS;
    assert!(FdtdSolver::new(cfg, &grid, &medium, GridSource::new_empty()).is_err());

    // Non-uniform spacing.
    let grid2 = Grid::new(16, 16, 16, DX, 2.0 * DX, DX).unwrap();
    assert!(FdtdSolver::new(base.clone(), &grid2, &medium, GridSource::new_empty()).is_err());

    // Spectral k-space correction bypasses the FD derivative.
    let mut cfg = base;
    cfg.kspace_correction = crate::forward::fdtd::config::KSpaceCorrectionMode::Spectral;
    assert!(FdtdSolver::new(cfg, &grid, &medium, GridSource::new_empty()).is_err());
}

/// The DRP leapfrog conserves the discrete energy in a lossless
/// medium, to the same standard as the Taylor path (KW-SOL-081's
/// bound): the DRP gradient/divergence pair is an exact
/// negative-adjoint pair, boundary cells included, so the energy
/// oscillates with the shadow Hamiltonian but does not drift.
#[test]
fn drp_lossless_leapfrog_conserves_energy() {
    use std::f64::consts::TAU;

    const N: usize = 64;
    const STEPS: usize = 2000;
    let grid = Grid::new(N, 4, 4, DX, DX, DX).unwrap();
    let medium = lossless_medium(&grid);
    let dt = 0.15 * DX / C0;
    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        dt,
        nt: STEPS + 1,
        derivative: FdtdDerivative::Drp,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();
    {
        let set = solver
            .drp_operator
            .as_ref()
            .expect("valid DRP configuration installs the DRP operator")
            .coefficients();
        assert_eq!(set.dimension(), 3);
        assert!(set.cfl_limit() > 0.0);
        assert!(set.design_ppw().is_finite() && set.design_ppw() > 0.0);
        assert!(set.sbar_max().is_finite() && set.sbar_max() > 0.0);
    }

    let k0 = TAU * 8.0 / (N as f64 * DX);
    for i in 0..N {
        let value = (k0 * i as f64 * DX).cos();
        for j in 0..4 {
            for k in 0..4 {
                solver.fields.p[[i, j, k]] = value;
            }
        }
    }
    let energy = |solver: &FdtdSolver| -> f64 {
        let bulk = RHO0 * C0 * C0;
        let potential: f64 = solver.fields.p.iter().map(|&p| p * p / (2.0 * bulk)).sum();
        let kinetic: f64 = solver
            .fields
            .ux
            .iter()
            .zip(solver.fields.uy.iter())
            .zip(solver.fields.uz.iter())
            .map(|((&ux, &uy), &uz)| 0.5 * RHO0 * (ux * ux + uy * uy + uz * uz))
            .sum();
        potential + kinetic
    };
    let initial = energy(&solver);
    assert!(initial > 0.0);
    let mut lowest = f64::INFINITY;
    let mut highest = 0.0_f64;
    for _ in 0..STEPS {
        solver.step_forward().unwrap();
        let current = energy(&solver) / initial;
        lowest = lowest.min(current);
        highest = highest.max(current);
    }
    assert!(
        highest < 1.1 && lowest > 0.9,
        "DRP discrete energy drifted to [{lowest:.4}, {highest:.4}] over {STEPS} steps"
    );
}

/// SPLAT construction: state installed on a lossy medium, carrying
/// zero persistent full-grid fields (C4 at solver level); the
/// excluded combinations are refused.
#[test]
fn splat_construction_and_guards() {
    let grid = Grid::new(32, 8, 8, DX, DX, DX).unwrap();
    let medium = lossy_medium(&grid);
    let base = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        dt: 0.2 * DX / C0,
        nt: 10,
        absorption: FdtdAbsorption::Splat {
            band_min_hz: 1.5e6,
            band_max_hz: 3.0e6,
        },
        ..Default::default()
    };
    let solver = FdtdSolver::new(base.clone(), &grid, &medium, GridSource::new_empty()).unwrap();
    let splat = solver
        .splat_absorption
        .as_ref()
        .expect("SPLAT configuration produced no SPLAT state");
    assert_eq!(splat.persistent_field_count(), 0);
    assert_eq!(splat.material_count(), 1);

    // Yoshida4: the calibration is per-step-h.
    let mut cfg = base.clone();
    cfg.temporal_scheme = TemporalScheme::Yoshida4;
    assert!(FdtdSolver::new(cfg, &grid, &medium, GridSource::new_empty()).is_err());

    // GPU path.
    let mut cfg = base.clone();
    cfg.enable_gpu_acceleration = true;
    assert!(FdtdSolver::new(cfg, &grid, &medium, GridSource::new_empty()).is_err());

    // Over-octave band: refused by the calibration itself.
    let mut cfg = base;
    cfg.absorption = FdtdAbsorption::Splat {
        band_min_hz: 1.0e6,
        band_max_hz: 3.0e6,
    };
    assert!(FdtdSolver::new(cfg, &grid, &medium, GridSource::new_empty()).is_err());
}

/// A SPLAT-configured solver attenuates a propagating mode at its
/// prescribed power-law rate: the energy envelope of mode 8
/// (f = 1.925 MHz, inside the calibration band) decays as
/// exp(−2 α(f) c t) with α from the medium's own power law, to
/// within the calibration's accuracy class (20% — the fit's worst
/// in-band error is ~1%, the envelope estimator and the mode's
/// boundary interactions dominate the slack).
#[test]
fn splat_solver_attenuates_mode_at_prescribed_rate() {
    use std::f64::consts::TAU;

    const N: usize = 64;
    let grid = Grid::new(N, 8, 8, DX, DX, DX).unwrap();
    let medium = lossy_medium(&grid);
    let dt = 0.2 * DX / C0;
    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        dt,
        nt: 4000,
        absorption: FdtdAbsorption::Splat {
            band_min_hz: 1.5e6,
            band_max_hz: 3.0e6,
        },
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();

    let k0 = TAU * 8.0 / (N as f64 * DX);
    for i in 0..N {
        let value = (k0 * i as f64 * DX).cos();
        for j in 0..8 {
            for k in 0..8 {
                solver.fields.p[[i, j, k]] = value;
            }
        }
    }
    let energy = |solver: &FdtdSolver| -> f64 {
        let bulk = RHO0 * C0 * C0;
        solver
            .fields
            .p
            .iter()
            .map(|&p| p * p / (2.0 * bulk))
            .sum::<f64>()
            + solver
                .fields
                .ux
                .iter()
                .zip(solver.fields.uy.iter())
                .zip(solver.fields.uz.iter())
                .map(|((&ux, &uy), &uz)| 0.5 * RHO0 * (ux * ux + uy * uy + uz * uz))
                .sum::<f64>()
    };
    // Mode frequency and steps per period.
    let f_mode = C0 / (8.0 * DX);
    let period_steps = (1.0 / (f_mode * dt)).round() as usize;
    // Sample the energy at the same phase each period, after two
    // periods of transient, and fit the log-envelope slope.
    let mut samples: Vec<(f64, f64)> = Vec::new();
    let total_steps = 3000;
    for step in 1..=total_steps {
        solver.step_forward().unwrap();
        if step % period_steps == 0 && step >= 2 * period_steps {
            samples.push(((step as f64) * dt, energy(&solver).ln()));
        }
    }
    let n = samples.len() as f64;
    let (sx, sy) = samples
        .iter()
        .fold((0.0, 0.0), |(x, y), s| (x + s.0, y + s.1));
    let sxx: f64 = samples.iter().map(|s| s.0 * s.0).sum();
    let sxy: f64 = samples.iter().map(|s| s.0 * s.1).sum();
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    // Energy decays as exp(−2 α c t): slope = −2 α c.
    let alpha_measured = -slope / (2.0 * C0);
    // Prescribed: alpha0 = 0.5 dB/cm at 1 MHz = 5.7565 Np/m, y = 1.1.
    let alpha0_np = 50.0 * (10.0_f64.ln() / 20.0);
    let alpha_prescribed = alpha0_np * (f_mode / 1.0e6).powf(1.1);
    let rel = (alpha_measured - alpha_prescribed).abs() / alpha_prescribed;
    assert!(
        rel < 0.20,
        "measured alpha {alpha_measured:.3} Np/m vs prescribed {alpha_prescribed:.3} \
         at {f_mode:.3e} Hz (rel {rel:.3})"
    );
}

/// DRP and SPLAT compose: both configured, the solver steps and
/// the lossy run's energy falls below the lossless DRP run's.
#[test]
fn drp_and_splat_compose() {
    use std::f64::consts::TAU;

    const N: usize = 48;
    let grid = Grid::new(N, 6, 6, DX, DX, DX).unwrap();
    let run = |medium: &HomogeneousMedium| -> f64 {
        let config = FdtdConfig {
            spatial_order: 2,
            staggered_grid: true,
            dt: 0.2 * DX / C0,
            nt: 400,
            derivative: FdtdDerivative::Drp,
            absorption: FdtdAbsorption::Splat {
                band_min_hz: 1.5e6,
                band_max_hz: 3.0e6,
            },
            ..Default::default()
        };
        let mut solver = FdtdSolver::new(config, &grid, medium, GridSource::new_empty()).unwrap();
        let k0 = TAU * 6.0 / (N as f64 * DX);
        for i in 0..N {
            let value = (k0 * i as f64 * DX).cos();
            for j in 0..6 {
                for k in 0..6 {
                    solver.fields.p[[i, j, k]] = value;
                }
            }
        }
        for _ in 0..300 {
            solver.step_forward().unwrap();
        }
        solver.fields.p.iter().map(|&p| p * p).sum()
    };
    let lossy = run(&lossy_medium(&grid));
    let lossless = run(&lossless_medium(&grid));
    assert!(lossy.is_finite() && lossless.is_finite());
    assert!(
        lossy < 0.9 * lossless,
        "SPLAT+DRP energy {lossy:e} not damped vs lossless {lossless:e}"
    );
}

#[test]
fn splat_rejects_post_construction_config_mutation() {
    let grid = Grid::new(32, 8, 8, DX, DX, DX).unwrap();
    let medium = lossy_medium(&grid);
    let dt = 0.2 * DX / C0;
    let base = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        dt,
        nt: 10,
        absorption: FdtdAbsorption::Splat {
            band_min_hz: 1.5e6,
            band_max_hz: 3.0e6,
        },
        ..Default::default()
    };

    // Confirm half-dt is independently valid at construction.
    let mut half_cfg = base.clone();
    half_cfg.dt = 0.5 * dt;
    assert!(FdtdSolver::new(half_cfg, &grid, &medium, GridSource::new_empty()).is_ok());

    let mut solver = FdtdSolver::new(base, &grid, &medium, GridSource::new_empty()).unwrap();
    solver.fields.p[[16, 4, 4]] = 1.0;

    // Positive control: unchanged configuration steps cleanly.
    assert!(solver.step_forward().is_ok());
    let p_snap = solver.fields.p.clone();
    let ux_snap = solver.fields.ux.clone();
    let uy_snap = solver.fields.uy.clone();
    let uz_snap = solver.fields.uz.clone();
    let step_snap = solver.time_step_index;
    let rec_snap = solver
        .sensor_recorder
        .checkpoint_state_view()
        .map_or(0, |(_, next_step, _)| next_step);

    let assert_unchanged = |s: &FdtdSolver| {
        assert_eq!(s.time_step_index, step_snap);
        assert_eq!(
            s.sensor_recorder
                .checkpoint_state_view()
                .map_or(0, |(_, next_step, _)| next_step),
            rec_snap
        );
        assert_eq!(s.fields.p.as_slice(), p_snap.as_slice());
        assert_eq!(s.fields.ux.as_slice(), ux_snap.as_slice());
        assert_eq!(s.fields.uy.as_slice(), uy_snap.as_slice());
        assert_eq!(s.fields.uz.as_slice(), uz_snap.as_slice());
    };

    // Mutating dt after construction must fail before touching solver state.
    solver.config.dt = 0.5 * dt;
    assert!(solver.step_forward().is_err());
    assert_unchanged(&solver);
    solver.config.dt = dt;

    // Mutating temporal_scheme to Yoshida4 must fail before touching solver state.
    solver.config.temporal_scheme = TemporalScheme::Yoshida4;
    assert!(solver.step_forward().is_err());
    assert_unchanged(&solver);
    solver.config.temporal_scheme = TemporalScheme::Leapfrog;

    // Mutating derivative after construction must fail before touching solver state.
    solver.config.derivative = FdtdDerivative::Drp;
    assert!(solver.step_forward().is_err());
    assert_unchanged(&solver);
    solver.config.derivative = FdtdDerivative::Taylor;

    // Restored configuration continues cleanly.
    assert!(solver.step_forward().is_ok());
    assert_eq!(solver.time_step_index, step_snap + 1);
}
