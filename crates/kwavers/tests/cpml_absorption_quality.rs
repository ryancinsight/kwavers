//! CPML Absorption Quality Tests
//!
//! # Theorem (CPML Recursive Convolution, Roden & Gedney 2000)
//! For the α=0, κ=1 special case used here, the recursive convolution coefficients are:
//! ```text
//!   b = exp(−σ · Δt)
//!   a = b − 1 = exp(−σ · Δt) − 1   (note: a < 0 since 0 < b < 1)
//! ```
//! Memory update: ψ^{n+1} = b·ψ^n + a·∇f^n
//! At first step (ψ⁰ = 0): ψ¹ = (b−1)·∇f → effective gradient = b·∇f (attenuated by exp(−σΔt)).
//!
//! Setting a=0 (the prior bug) disables convolutional memory entirely: ψ stays 0 and
//! the gradient is passed through unmodified — CPML degrades to basic split-field PML.
//!
//! # References
//! - Roden & Gedney (2000). Microwave Opt. Tech. Lett. 27(5), 334–339.
//! - Treeby & Cox (2010). J. Biomed. Opt. 15(2), 021314.

use kwavers_boundary::cpml::{CPMLConfig, CPMLProfiles};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_solver::fdtd::{FdtdConfig, FdtdSolver};
use kwavers_source::GridSource;

/// Theorem (CPML a-coefficient correctness, Roden & Gedney 2000):
/// In PML cells (where σ > 0), a_coeff = b_coeff − 1 < 0.
/// At interior cells (σ = 0): b = exp(0) = 1, so a = 0 (no memory needed).
/// Setting a = 0 everywhere silently disables convolutional memory and degrades CPML
/// to basic split-field PML with degraded oblique-incidence absorption.
#[test]
fn test_cpml_a_coeff_equals_b_minus_1() -> KwaversResult<()> {
    let nx = 32;
    let thickness = 8;
    let dx = 1e-3;
    let c0 = 1500.0;
    let dt = 0.3 * dx / c0;

    let grid = Grid::new(nx, nx, nx, dx, dx, dx)?;
    let config = CPMLConfig::with_thickness(thickness);

    let profiles = CPMLProfiles::new(&config, &grid, c0, dt)?;

    // In PML cells, a_coeff must be exactly b_coeff - 1.0 (Roden & Gedney 2000, Eq. 9).
    // Verify for x-direction (PML occupies indices [0, thickness) and [nx-thickness, nx)).
    let mut found_pml_cell = false;
    for i in 0..nx {
        let a = profiles.a_x[i];
        let b = profiles.b_x[i];
        let sigma = profiles.sigma_x[i];

        if sigma > 0.0 {
            found_pml_cell = true;
            // a must be b - 1 (which is negative since 0 < b < 1)
            assert!(
                a < 0.0,
                "a_x[{}] = {} should be negative in PML region (sigma={})",
                i,
                a,
                sigma
            );
            assert!(
                (a - (b - 1.0)).abs() < 1e-12,
                "a_x[{}] = {:.6e} != b_x[{}] - 1 = {:.6e} (Roden & Gedney violation)",
                i,
                a,
                i,
                b - 1.0
            );
            // b must be strictly between 0 and 1 (exponential decay)
            assert!(b > 0.0 && b < 1.0, "b_x[{}] = {} must be in (0,1)", i, b);
        } else {
            // Interior cells: sigma=0 → b=1, a=0 (no memory needed)
            assert!(
                (b - 1.0).abs() < 1e-12,
                "b_x[{}] = {} should be 1 at interior (sigma=0)",
                i,
                b
            );
            assert!(
                a.abs() < 1e-12,
                "a_x[{}] = {} should be 0 at interior (sigma=0)",
                i,
                a
            );
        }
    }

    assert!(
        found_pml_cell,
        "No PML cells found — check CPMLConfig thickness setting"
    );

    // Also verify y and z directions for symmetry
    for i in 0..nx {
        let a = profiles.a_y[i];
        let b = profiles.b_y[i];
        if profiles.sigma_y[i] > 0.0 {
            assert!(
                (a - (b - 1.0)).abs() < 1e-12,
                "a_y[{}] = {:.6e} != b_y[{}] - 1 = {:.6e}",
                i,
                a,
                i,
                b - 1.0
            );
        }
        let a = profiles.a_z[i];
        let b = profiles.b_z[i];
        if profiles.sigma_z[i] > 0.0 {
            assert!(
                (a - (b - 1.0)).abs() < 1e-12,
                "a_z[{}] = {:.6e} != b_z[{}] - 1 = {:.6e}",
                i,
                a,
                i,
                b - 1.0
            );
        }
    }

    Ok(())
}

/// Run the central-Gaussian-pulse CPML absorption scenario with a given PML
/// `thickness` (fixed CFL `dt = 0.3·dx/c`, 300 steps). Returns
/// `(energy_0, energy_final)` — the domain acoustic energy before propagation and
/// after the pulse has reached and been absorbed by the PML. SSOT for the
/// single-thickness absorption test and the thickness-sweep stability test.
fn run_cpml_absorption(thickness: usize) -> KwaversResult<(f64, f64)> {
    let nx = 40;
    let dx = 1e-3;
    let c0 = 1500.0;
    let rho0 = 1000.0;

    let grid = Grid::new(nx, nx, nx, dx, dx, dx)?;
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    let dt = 0.3 * dx / c0;
    let n_total = 300;

    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        cfl_factor: 0.3,
        nt: n_total,
        dt,
        ..Default::default()
    };

    let source = GridSource::new_empty();
    let mut solver = FdtdSolver::new(config, &grid, &medium, source)?;

    let cpml_config = CPMLConfig::with_thickness(thickness);
    solver.enable_cpml(cpml_config, dt, c0)?;

    // Inject a Gaussian pressure pulse at the center (width = 3 cells).
    let (cx, cy, cz) = ((nx / 2) as f64, (nx / 2) as f64, (nx / 2) as f64);
    let width_sq = 9.0; // (3 cells)²
    for i in 0..nx {
        for j in 0..nx {
            for k in 0..nx {
                let r2 =
                    (i as f64 - cx).powi(2) + (j as f64 - cy).powi(2) + (k as f64 - cz).powi(2);
                solver.fields.p[[i, j, k]] = 1e5 * (-r2 / width_sq).exp();
            }
        }
    }

    let energy_0: f64 = solver.fields.p.iter().map(|&v| v * v).sum::<f64>() * dx.powi(3);
    for _ in 0..n_total {
        solver.step_forward()?;
    }
    let energy_final: f64 = solver.fields.p.iter().map(|&v| v * v).sum::<f64>() * dx.powi(3);
    Ok((energy_0, energy_final))
}

/// Theorem (CPML energy absorption, Treeby & Cox 2010):
/// With CPML active, acoustic energy in the domain decays after the source is removed,
/// because waves propagating into PML regions are attenuated.
/// Without CPML, hard-wall reflections recirculate energy indefinitely.
///
/// Test: run FDTD with a pressure source for N_src steps, then remove source and
/// run N_free steps. The energy at the end should be strictly less than the peak energy.
#[test]
fn test_cpml_absorbs_outgoing_waves() -> KwaversResult<()> {
    let (energy_0, energy_final) = run_cpml_absorption(10)?;
    // With 10-cell PML and 300 steps (wave crosses ~8 PML lengths), expect > 50% absorption
    assert!(
        energy_final < 0.5 * energy_0,
        "CPML should have absorbed outgoing wave significantly: energy_0={energy_0:.3e}, energy_final={energy_final:.3e}, ratio={:.3}",
        energy_final / energy_0
    );
    Ok(())
}

/// Theorem (CPML preserves CFL stability across thicknesses, Komatitsch & Martin 2007):
/// The CFS-CPML recursion `b = exp[−(σ/κ+α)Δt] ∈ (0,1]` is non-amplifying, so for a
/// fixed CFL-respecting `Δt` the augmented scheme stays stable independent of PML
/// thickness — thicker layers absorb *more*, never destabilize. A thin layer that
/// imposed a stricter CFL (or a thick one that blew up) would violate this.
///
/// Test: sweep the PML thickness; for each, the post-propagation energy must stay
/// finite (no blow-up) and decay below the initial energy (stable absorption), and
/// absorption must be monotone non-decreasing in thickness.
#[test]
fn test_cpml_stable_across_thicknesses() -> KwaversResult<()> {
    let mut prev_ratio = f64::INFINITY;
    for thickness in [6usize, 8, 10, 12] {
        let (energy_0, energy_final) = run_cpml_absorption(thickness)?;
        assert!(
            energy_final.is_finite(),
            "thickness={thickness}: CPML must not blow up (energy_final={energy_final})"
        );
        assert!(
            energy_final < energy_0,
            "thickness={thickness}: CPML must remain stably absorbing: e0={energy_0:.3e}, ef={energy_final:.3e}"
        );
        let ratio = energy_final / energy_0;
        // Thicker PML absorbs at least as well (allow small FP slack for the discrete profile).
        assert!(
            ratio <= prev_ratio + 1e-3,
            "thickness={thickness}: absorption must not worsen with thickness: ratio={ratio:.4} vs prev={prev_ratio:.4}"
        );
        prev_ratio = ratio;
    }
    Ok(())
}

/// The native CPML wall uses alpha times c/dx, independently of the target metadata.
#[test]
fn test_cpml_sigma_max_matches_theory() -> KwaversResult<()> {
    let nx = 64;
    let thickness = 20;
    let dx = 1e-3;
    let c0 = 1500.0;
    let dt = 0.3 * dx / c0;

    let grid = Grid::new(nx, nx, nx, dx, dx, dx)?;
    let config = CPMLConfig {
        polynomial_order: 4.0,
        target_reflection: 1e-6,
        ..CPMLConfig::with_thickness(thickness)
    };

    let profiles = CPMLProfiles::new(&config, &grid, c0, dt)?;

    for i in 0..=thickness {
        let q = (thickness - i) as f64 / thickness as f64;
        let expected = 3.0 * (c0 / dx) * q.powi(4);
        assert!((profiles.sigma_x[i] - expected).abs() <= 1e-12 * (c0 / dx));
        assert!((profiles.sigma_x[nx - 1 - i] - expected).abs() <= 1e-12 * (c0 / dx));
    }
    Ok(())
}
