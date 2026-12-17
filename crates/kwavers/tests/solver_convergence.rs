//! Convergence tests for the production FDTD and PSTD solvers (#1361).
//!
//! Both tests drive the **production** solvers (`FdtdSolver`,
//! `PSTDSolver`) on a thin 3D slab whose field varies only along x, so the
//! 1D d'Alembert solution of the wave equation is the exact reference:
//!
//! ```text
//! p(x, 0) = G(x),   ∂p/∂t(x, 0) = 0
//! p(x, t) = ½ · [ G(x − ct) + G(x + ct) ]
//! u(x, t) = [ G(x − ct) − G(x + ct) ] / (2ρc)
//! ```
//!
//! where `G(x) = p0 · exp(−(x − xc)² / (2σ²))` is the Gaussian profile.
//!
//! The final time is short enough that neither pulse reaches a boundary
//! (FDTD) or wraps around the periodic domain (PSTD), so the whole-line
//! d'Alembert solution is the continuum limit of the discrete problem on
//! both solvers.
//!
//! # Seeding is load-bearing (the KW-SOL-092 trap)
//!
//! Both solvers carry velocity staggered in time (at `t = −Δt/2` relative
//! to pressure) and in space (on faces). Seeding `u = 0` — the naive
//! "pulse at rest" — is an O(Δt) inconsistency in the initial state that
//! masquerades as a property of the scheme: it drops the FDTD run to
//! observed order ≈ 0.8 and leaves the PSTD run with an error ∝ Δt·Δx
//! (measured: 1.4e-2 at nx=128 where the consistent seed gives 4.3e-12).
//! Both runs therefore seed the *exact* d'Alembert velocity at the
//! solver's own staggered positions:
//!
//! * FDTD: pressure at cell centres `(i + ½)·Δx`; `ux` at faces
//!   `(i + 1)·Δx`, `t = −Δt/2` — the convention the solver's own temporal
//!   benchmarks pin (`solver/tests/time_integration.rs`).
//! * PSTD: pressure/density at nodes `i·Δx`; `ux` at faces
//!   `(i + ½)·Δx`, `t = −Δt/2`. PSTD pressure is seeded through the split
//!   density perturbations (the solver's dynamic state; `update_pressure`
//!   recomputes `p = c²·Σρ` every step), split equally per the EOS — the
//!   seeding pattern of `energy_conservation_test.rs`.
//!
//! # Assertions, and why they differ per solver
//!
//! * **FDTD** is a finite-order scheme: with Δt ∝ Δx at fixed CFL number,
//!   the relative L2 error must fall with an observed order ≈ 2 (2nd-order
//!   staggered leapfrog). Asserted as a **convergence slope**.
//! * **PSTD** differentiates spectrally and its κ-corrected leapfrog is
//!   dispersion-exact in a homogeneous medium, so once the seed is
//!   consistent the spatial error **collapses** — faster than any
//!   algebraic order — until it reaches a round-off **floor**. A log-log
//!   slope is therefore the wrong statistic (it would report whatever
//!   algebraic tail happens to dominate, not spectral convergence).
//!   Asserted as collapse between the first two resolutions plus a
//!   pinned floor at the finest.
//!
//! This file previously implemented a private 1D finite-difference scheme
//! (and a second copy of it labelled "PSTD") and measured that instead of
//! the production solvers; see #1361.

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_solver::fdtd::{FdtdConfig, FdtdSolver};
use kwavers_solver::forward::pstd::config::{BoundaryConfig, KSpaceMethod, PSTDConfig};
use kwavers_solver::forward::pstd::implementation::core::orchestrator::PSTDSolver;
use kwavers_source::GridSource;

/// Sound speed of the homogeneous fixture medium [m/s].
const C0: f64 = 1480.0;
/// Density of the fixture medium [kg/m³].
const RHO0: f64 = 1000.0;
/// Domain length along x [m].
const LENGTH: f64 = 10.0e-3;
/// Gaussian width σ [m].
const SIGMA: f64 = 0.5e-3;
/// Initial pulse amplitude [Pa].
const P0: f64 = 1.0e5;
/// Nominal final time [s]; each run adjusts to a whole number of steps and
/// evaluates the reference at the *actual* final time.
const T_FINAL: f64 = 1.0e-6;
/// Slab thickness in y and z [cells]. The field is uniform in y/z, so the
/// slab isolates the 1D x-mode exactly as in `fdtd_convergence_order.rs`.
const SLAB: usize = 4;
/// CFL number for both solvers: Δt = CFL · Δx / c.
const CFL: f64 = 0.25;

/// Gaussian profile `G(x) = p0 · exp(−(x − xc)² / (2σ²))`.
fn gaussian(x: f64, center: f64) -> f64 {
    P0 * (-0.5 * ((x - center) / SIGMA).powi(2)).exp()
}

/// Exact d'Alembert pressure at position `x`, time `t`.
fn analytical_pressure(x: f64, t: f64, center: f64) -> f64 {
    0.5 * gaussian(x - C0 * t, center) + 0.5 * gaussian(x + C0 * t, center)
}

/// Exact d'Alembert velocity at position `x`, time `t`:
/// `u = [G(x − ct) − G(x + ct)] / (2ρc)`.
fn analytical_velocity(x: f64, t: f64, center: f64) -> f64 {
    (gaussian(x - C0 * t, center) - gaussian(x + C0 * t, center)) / (2.0 * RHO0 * C0)
}

/// Relative L2 error of `numerical` against the d'Alembert reference,
/// evaluated at the per-solver node positions `xs` (the field is uniform
/// in y/z, so every (j, k) slice carries the same profile).
fn relative_l2_error(numerical: &leto::Array3<f64>, xs: &[f64], t: f64, center: f64) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for i in 0..xs.len() {
        let exact = analytical_pressure(xs[i], t, center);
        for j in 0..SLAB {
            for k in 0..SLAB {
                let diff = numerical[[i, j, k]] - exact;
                err_sq += diff * diff;
                ref_sq += exact * exact;
            }
        }
    }
    (err_sq / ref_sq.max(1e-30)).sqrt()
}

/// Run the production FDTD solver on the fixture at `nx` cells along x
/// and return the relative L2 error at the final time.
fn fdtd_error(nx: usize) -> KwaversResult<f64> {
    let dx = LENGTH / nx as f64;
    let dt = CFL * dx / C0;
    let n_steps = (T_FINAL / dt).round() as usize;
    let t_final = n_steps as f64 * dt;
    let center = LENGTH / 2.0;

    let grid = Grid::new(nx, SLAB, SLAB, dx, dx, dx)?;
    let medium = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, &grid);
    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        cfl_factor: CFL,
        dt,
        nt: n_steps,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty())?;

    // Pressure at cell centres; ux at faces (i + 1)·Δx, t = −Δt/2.
    let xs: Vec<f64> = (0..nx).map(|i| (i as f64 + 0.5) * dx).collect();
    for i in 0..nx {
        let p_init = gaussian(xs[i], center);
        let u_init = analytical_velocity((i as f64 + 1.0) * dx, -dt / 2.0, center);
        for j in 0..SLAB {
            for k in 0..SLAB {
                solver.fields.p[[i, j, k]] = p_init;
                solver.fields.ux[[i, j, k]] = u_init;
            }
        }
    }

    for _ in 0..n_steps {
        solver.step_forward()?;
    }

    Ok(relative_l2_error(&solver.fields.p, &xs, t_final, center))
}

/// Run the production PSTD solver on the fixture at `nx` cells along x
/// and return the relative L2 error at the final time.
fn pstd_error(nx: usize) -> KwaversResult<f64> {
    let dx = LENGTH / nx as f64;
    let dt = CFL * dx / C0;
    let n_steps = (T_FINAL / dt).round() as usize;
    let t_final = n_steps as f64 * dt;
    let center = LENGTH / 2.0;

    let grid = Grid::new(nx, SLAB, SLAB, dx, dx, dx)?;
    let medium = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, &grid);
    let config = PSTDConfig {
        dt,
        nt: n_steps,
        kspace_method: KSpaceMethod::KSpaceFirstOrder,
        boundary: BoundaryConfig::None,
        ..Default::default()
    };
    let mut solver = PSTDSolver::new(config, grid.clone(), &medium, GridSource::default())?;

    // Density/pressure at nodes i·Δx; ux at faces (i + ½)·Δx, t = −Δt/2.
    let xs: Vec<f64> = (0..nx).map(|i| i as f64 * dx).collect();
    for i in 0..nx {
        let p_init = gaussian(xs[i], center);
        let rho_split = p_init / (3.0 * C0 * C0);
        let u_init = analytical_velocity((i as f64 + 0.5) * dx, -dt / 2.0, center);
        for j in 0..SLAB {
            for k in 0..SLAB {
                solver.rhox[[i, j, k]] = rho_split;
                solver.rhoy[[i, j, k]] = rho_split;
                solver.rhoz[[i, j, k]] = rho_split;
                solver.fields.p[[i, j, k]] = p_init;
                solver.fields.ux[[i, j, k]] = u_init;
            }
        }
    }

    for _ in 0..n_steps {
        solver.step_forward()?;
    }

    Ok(relative_l2_error(&solver.fields.p, &xs, t_final, center))
}

/// FDTD convergence on the d'Alembert Gaussian: the observed order
/// between successive refinements must be ≈ 2 (2nd-order staggered
/// leapfrog with Δt ∝ Δx). Measured when this test was written:
/// errors 1.58e-2 → 3.93e-3 → 9.80e-4, observed orders 2.01 and 2.00.
#[test]
fn test_fdtd_convergence_1d() -> KwaversResult<()> {
    let resolutions = [64usize, 128, 256];
    let mut errors = Vec::new();
    for &nx in &resolutions {
        errors.push(fdtd_error(nx)?);
    }

    for (idx, &err) in errors.iter().enumerate() {
        assert!(
            err.is_finite() && err > 0.0,
            "FDTD error at nx={} is not positive finite: {err:.4e}",
            resolutions[idx]
        );
    }
    assert!(
        errors[1] < errors[0] && errors[2] < errors[1],
        "FDTD errors must decrease under refinement: {errors:?}"
    );

    let rate_coarse = (errors[0] / errors[1]).log2();
    let rate_fine = (errors[1] / errors[2]).log2();
    assert!(
        (1.8..=2.2).contains(&rate_coarse),
        "FDTD observed order (64→128) = {rate_coarse:.3}, expected ≈ 2; errors: {errors:?}"
    );
    assert!(
        (1.8..=2.2).contains(&rate_fine),
        "FDTD observed order (128→256) = {rate_fine:.3}, expected ≈ 2; errors: {errors:?}"
    );

    Ok(())
}

/// PSTD convergence on the d'Alembert Gaussian: spectral accuracy shows
/// up as **error collapse**, not an algebraic slope. Measured when this
/// test was written: 6.5e-7 at nx=32 (the Gaussian is only 1.6 cells wide
/// there), collapsing ~1e5× to 5.5e-12 at nx=64 and reaching the round-off
/// floor 4.3e-12 at nx=128. A broken spectral derivative — wrong
/// wavenumbers, a finite-difference fallback, a mis-seeded staggered
/// velocity — cannot produce this signature.
#[test]
fn test_pstd_spectral_error_collapse() -> KwaversResult<()> {
    let resolutions = [32usize, 64, 128];
    let mut errors = Vec::new();
    for &nx in &resolutions {
        errors.push(pstd_error(nx)?);
    }

    for (idx, &err) in errors.iter().enumerate() {
        assert!(
            err.is_finite() && err > 0.0,
            "PSTD error at nx={} is not positive finite: {err:.4e}",
            resolutions[idx]
        );
    }

    // Collapse: ≥ 100× from the under-resolved grid to the resolved one
    // (measured ≈ 1.2e5×; the bound leaves three orders of headroom).
    assert!(
        errors[1] < errors[0] / 100.0,
        "PSTD error must collapse 32→64: {:.4e} → {:.4e} (less than 100x)",
        errors[0],
        errors[1]
    );

    // Floor: once collapsed, the error sits at round-off and does not
    // grow again under further refinement.
    assert!(
        errors[2] <= errors[1],
        "PSTD error must not grow past the floor 64→128: {:.4e} → {:.4e}",
        errors[1],
        errors[2]
    );
    const PINNED_FLOOR: f64 = 1.0e-9;
    assert!(
        errors[2] < PINNED_FLOOR,
        "PSTD finest-grid error {:.4e} exceeds the pinned floor {PINNED_FLOOR:.1e} \
         (measured 4.3e-12 when this test was written)",
        errors[2]
    );

    Ok(())
}
