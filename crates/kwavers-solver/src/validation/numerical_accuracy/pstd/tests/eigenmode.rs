//! Travelling-wave initial state of the first-order k-space PSTD (#1883).
//!
//! The solver holds `p` and `ρ` at step `n` on the nodes and `u_x` at step
//! `n − ½` half a cell to the right (Treeby & Cox 2010, J. Biomed. Opt. 15(2)
//! 021314, Eqs. 8–11; k-Wave `kspaceFirstOrder` with `ddx_k_shift_pos`). With
//! `κ = sinc(c·k·Δt/2)` built on `c_ref = c` each Fourier mode of
//! `p = f(x − ct)`, `u_x = p/(ρc)` is then an exact eigenvector advancing by
//! `ω·Δt = c·k·Δt`, so a homogeneous periodic run reproduces the travelling
//! wave to rounding at any resolution the grid carries.

use crate::forward::pstd::config::BoundaryConfig;
use crate::pstd::PSTDConfig;
use crate::pstd::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;

pub(super) const C0: f64 = SOUND_SPEED_WATER_SIM;
pub(super) const RHO0: f64 = DENSITY_WATER_NOMINAL;

/// A 1-D periodic PSTD of `n` cells of `dx` and step `dt` in water whose sound
/// speed is `speed_scale·C0`, seeded with the right-going wave `profile`
/// built for `C0`: exact for `speed_scale = 1`, so any other scale is a
/// solver speed error the tests must catch.
pub(super) fn seeded_solver(
    n: usize,
    dx: f64,
    dt: f64,
    speed_scale: f64,
    profile: impl Fn(f64) -> f64,
) -> PSTDSolver {
    let mut config = PSTDConfig {
        dt,
        nt: 1,
        boundary: BoundaryConfig::None,
        ..PSTDConfig::default()
    };
    config.anti_aliasing.enabled = false;
    let grid = Grid::new(n, 1, 1, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::from_minimal(RHO0, speed_scale * C0, &grid);
    let mut solver =
        PSTDSolver::new(config, grid, &medium, kwavers_source::GridSource::default()).unwrap();
    for i in 0..n {
        let x = i as f64 * dx;
        let p = profile(x);
        solver.fields.p[[i, 0, 0]] = p;
        solver.rhox[[i, 0, 0]] = p / (C0 * C0);
        solver.rhoy[[i, 0, 0]] = 0.0;
        solver.rhoz[[i, 0, 0]] = 0.0;
        // u_x(x + Δx/2, −Δt/2) = f(x + Δx/2 + C0·Δt/2)/(ρc).
        solver.fields.ux[[i, 0, 0]] = profile(x + 0.5 * dx + 0.5 * C0 * dt) / (RHO0 * C0);
    }
    solver
}

/// Phase error \[rad] and amplitude of a unit plane wave `sin(kx − ωt)` with
/// `cells_per_wavelength` points per wavelength, `wavelengths` periods on the
/// periodic line, after `steps` steps at Courant number `cfl`, against the
/// exact `sin(kx − ω·steps·Δt)` for `C0`.
pub(super) fn plane_wave_phase_error(
    cells_per_wavelength: usize,
    wavelengths: usize,
    cfl: f64,
    steps: usize,
    speed_scale: f64,
) -> (f64, f64) {
    let wavelength = C0 / kwavers_core::constants::numerical::MHZ_TO_HZ;
    let dx = wavelength / cells_per_wavelength as f64;
    let dt = cfl * dx / C0;
    let k = std::f64::consts::TAU / wavelength;
    let n = cells_per_wavelength * wavelengths;
    let mut solver = seeded_solver(n, dx, dt, speed_scale, |x| (k * x).sin());
    for _ in 0..steps {
        solver.step_forward().unwrap();
    }
    // Least squares on the orthogonal pair sin, cos of `kx − ωT` over whole
    // periods: p = a·sin + b·cos = R·sin(· + φ).
    let shift = k * C0 * dt * steps as f64;
    let (mut a, mut b) = (0.0, 0.0);
    for i in 0..n {
        let theta = k * i as f64 * dx - shift;
        let p = solver.fields.p[[i, 0, 0]];
        a += p * theta.sin();
        b += p * theta.cos();
    }
    let scale = 2.0 / n as f64;
    let (a, b) = (a * scale, b * scale);
    (b.atan2(a), a.hypot(b))
}
