//! The additive velocity source's k-space correction is a spectral filter on
//! the source field, as in k-Wave, not a per-voxel gain (#1565).
//!
//! k-Wave (`kspaceFirstOrder3D`, additive `u_mode`):
//! `ux_sgx += real(ifftn(source_kappa .* fftn(source_mat)))` with
//! `source_kappa = ifftshift(cos(c_ref·|k|·Δt/2))`, a k-space array.

use super::super::super::orchestrator::PSTDSolver;
use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig};
use kwavers_grid::Grid;
use kwavers_math::fft::shift_operators::generate_source_kappa;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::{GridSource, SourceMode};

const N: usize = 16;
const DX: f64 = 1e-3;
const C0: f64 = 1500.0;
const RHO0: f64 = 1000.0;
const STEPS: usize = 6;

fn dt() -> f64 {
    0.3 * DX / C0
}

/// A unit `u_x` impulse at `cell` on the first step, run for `STEPS` steps on
/// a periodic homogeneous grid.
fn run_impulse(cell: [usize; 3]) -> PSTDSolver {
    let grid = Grid::new(N, N, N, DX, DX, DX).expect("grid");
    let medium = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, &grid);
    let mut u_mask = leto::Array3::<f64>::zeros((N, N, N));
    u_mask[cell] = 1.0;
    let mut u_signal = leto::Array3::<f64>::zeros((3, 1, STEPS));
    u_signal[[0, 0, 0]] = 1.0;
    let source = GridSource {
        u_mask: Some(u_mask),
        u_signal: Some(u_signal),
        u_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    };
    let config = PSTDConfig {
        dt: dt(),
        nt: STEPS,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        ..Default::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, source).expect("solver");
    solver.step_forward().expect("first step");
    solver
}

/// After the injecting step, `u_x` at the source is the additive scale
/// `2·c₀·Δt/Δx` times the filtered impulse's value there, which is the mean
/// of `source_kappa` over all wavenumbers — wherever the source sits. The
/// per-voxel reading gave 1.0 at the grid centre and `cos(c·π/Δx·Δt/2)` at
/// `i = 0`, an 11 % spread on this grid.
#[test]
fn velocity_impulse_amplitude_is_the_filtered_impulse_at_any_position() {
    let kappa = generate_source_kappa(N, N, N, DX, DX, DX, C0, dt());
    let mean_kappa = kappa.iter().sum::<f64>() / kappa.len() as f64;
    let expected = 2.0 * C0 * dt() / DX * mean_kappa;
    for cell in [[N / 2, N / 2, N / 2], [0, N / 2, N / 2], [3, 11, 5]] {
        let solver = run_impulse(cell);
        let measured = solver.fields.ux[cell];
        assert!(
            ((measured - expected) / expected).abs() < 1e-12,
            "u_x at {cell:?} is {measured:.15e}, k-Wave's filtered impulse gives {expected:.15e}"
        );
    }
}

/// A homogeneous periodic medium is translation invariant, so a source moved by
/// `s` cells must produce the same field moved by `s` cells. A gain chosen by
/// grid position breaks that.
#[test]
fn translated_velocity_source_translates_the_field() {
    let mut a = run_impulse([N / 2, N / 2, N / 2]);
    let mut b = run_impulse([3, N / 2, N / 2]);
    for _ in 1..STEPS {
        a.step_forward().expect("step a");
        b.step_forward().expect("step b");
    }
    let shift = N / 2 - 3;
    let peak = a.fields.p.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(peak > 0.0, "the impulse must reach the pressure field");
    let mut worst = 0.0_f64;
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                let moved = b.fields.p[[(i + N - shift) % N, j, k]];
                worst = worst.max((a.fields.p[[i, j, k]] - moved).abs());
            }
        }
    }
    assert!(
        worst <= 1e-12 * peak,
        "translated source differs by {worst:e} against a peak of {peak:e}"
    );
}
