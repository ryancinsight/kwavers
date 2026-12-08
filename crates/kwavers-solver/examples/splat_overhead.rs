//! SPLAT overhead benchmark (Pinton 2026 production stage).
//!
//! Measures, on one homogeneous lossy grid:
//!   1. the lossless staggered step (baseline),
//!   2. the SPLAT step with the filter **fused** into the pressure
//!      update (the production path),
//!   3. the SPLAT step with the filter applied as a separate
//!      **unfused** pass (the Stage 3 prototype's form, +9.7% in
//!      2D there),
//! and reports both overheads against the baseline. The paper's
//! "≤ 5%" figure is a fused GPU property; this CPU number is
//! whatever it measures — run it and quote the output, not the
//! paper.
//!
//! Run: `cargo run --release --example splat_overhead -p kwavers-solver`

#![expect(
    clippy::print_stdout,
    reason = "benchmark reports its timings on stdout by design"
)]

use std::time::Instant;

use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_solver::forward::fdtd::absorption::SplatAbsorption;
use kwavers_solver::forward::fdtd::config::{FdtdAbsorption, FdtdConfig};
use kwavers_solver::forward::fdtd::solver::FdtdSolver;
use kwavers_source::GridSource;

const N: usize = 96;
const DX: f64 = 1.0e-4;
const C0: f64 = 1540.0;
const STEPS: usize = 60;

fn medium(grid: &Grid) -> HomogeneousMedium {
    let mut medium = HomogeneousMedium::new(1000.0, C0, 0.0, 0.0, grid);
    medium.set_acoustic_properties(0.5, 1.1, 0.0).unwrap();
    medium
}

fn timed_step_time(config: FdtdConfig, grid: &Grid, medium: &HomogeneousMedium) -> f64 {
    let mut solver = FdtdSolver::new(config, grid, medium, GridSource::new_empty()).unwrap();
    // Non-trivial field so every pass does real work.
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                solver.fields.p[[i, j, k]] = ((i * 7 + j * 13 + k * 29) % 101) as f64 / 101.0 - 0.5;
            }
        }
    }
    // Warm-up.
    for _ in 0..5 {
        solver.step_forward().unwrap();
    }
    let start = Instant::now();
    for _ in 0..STEPS {
        solver.step_forward().unwrap();
    }
    start.elapsed().as_secs_f64() / STEPS as f64
}

fn main() {
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let medium = medium(&grid);
    let dt = 0.2 * DX / C0;

    let base_config = FdtdConfig {
        spatial_order: 4,
        staggered_grid: true,
        dt,
        nt: STEPS + 10,
        ..Default::default()
    };
    let t_base = timed_step_time(base_config, &grid, &medium);

    let splat_config = FdtdConfig {
        spatial_order: 4,
        staggered_grid: true,
        dt,
        nt: STEPS + 10,
        absorption: FdtdAbsorption::Splat {
            band_min_hz: 1.5e6,
            band_max_hz: 3.0e6,
        },
        ..Default::default()
    };
    let t_fused = timed_step_time(splat_config, &grid, &medium);

    // Unfused: lossless step + a separate full-grid filter pass per
    // step (the SplatAbsorption is driven directly here).
    let materials = kwavers_medium::material_fields::MaterialFields::sample(&medium, &grid);
    let ctx = kwavers_medium::absorption::SplatCalibrationContext {
        band_min_hz: 1.5e6,
        band_max_hz: 3.0e6,
        dx_m: DX,
        dt_s: dt,
        dimension: 3,
    };
    let mut splat = SplatAbsorption::new(&materials, ctx).unwrap();
    let mut solver = FdtdSolver::new(
        base_config_for_unfused(dt),
        &grid,
        &medium,
        GridSource::new_empty(),
    )
    .unwrap();
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                solver.fields.p[[i, j, k]] = ((i * 7 + j * 13 + k * 29) % 101) as f64 / 101.0 - 0.5;
            }
        }
    }
    for _ in 0..5 {
        solver.step_forward().unwrap();
        splat.apply_unfused(&mut solver.fields.p);
    }
    let start = Instant::now();
    for _ in 0..STEPS {
        solver.step_forward().unwrap();
        splat.apply_unfused(&mut solver.fields.p);
    }
    let t_unfused = start.elapsed().as_secs_f64() / STEPS as f64;

    println!("grid: {N}^3, dx = {DX:.0e} m, c = {C0} m/s, dt = {dt:.3e} s, steps timed: {STEPS}");
    println!("lossless step:            {:8.3} ms", t_base * 1e3);
    println!(
        "SPLAT fused step:         {:8.3} ms  ({:+.1}% vs lossless)",
        t_fused * 1e3,
        100.0 * (t_fused / t_base - 1.0)
    );
    println!(
        "SPLAT unfused step:       {:8.3} ms  ({:+.1}% vs lossless)",
        t_unfused * 1e3,
        100.0 * (t_unfused / t_base - 1.0)
    );
    println!(
        "SPLAT persistent full-grid fields: {}",
        splat.persistent_field_count()
    );
}

fn base_config_for_unfused(dt: f64) -> FdtdConfig {
    FdtdConfig {
        spatial_order: 4,
        staggered_grid: true,
        dt,
        nt: STEPS + 10,
        ..Default::default()
    }
}
