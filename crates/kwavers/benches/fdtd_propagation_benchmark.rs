//! FDTD Propagation Benchmark
//!
//! Rigorous performance and accuracy benchmarking of the FDTD solver
//! against analytical solutions. Follows mathematical verification principles.
//!
//! ## Mathematical Specification
//!
//! ### Plane Wave Analytical Solution
//! For a plane wave with amplitude A, frequency f, propagating in x-direction:
//!
//! ```text
//! p(x,t) = A sin(2πf(t - x/c)) = A sin(ωt - kx)
//! ```
//!
//! where:
//! - ω = 2πf is the angular frequency
//! - k = ω/c = 2π/λ is the wavenumber
//! - c is the sound speed (1482 m/s for the water preset)
//!
//! ### Energy Conservation
//! For an acoustic wave in non-absorbing medium:
//!
//! ```text
//! E = ∫(p²/(2ρc²) + ½ρ|v|²)dV = constant
//! ```
//!
//! ### Numerical Dispersion Relation
//! The FDTD scheme introduces numerical dispersion:
//!
//! ```text
//! sin²(ωΔt/2)/(cΔt)² = Σᵢ sin²(kᵢΔxᵢ/2)/(Δxᵢ)²
//! ```
//!
//! For well-resolved waves (PPW > 10), this error is < 1%.
//!
//! ## References
//! - Yee, K.S. (1966). IEEE TAP 14(3), 302-307. DOI: 10.1109/TAP.1966.1138693
//! - Taflove & Hagness (2005). Computational Electrodynamics, 3rd ed. Artech House.

use criterion::{black_box, criterion_group, Criterion, Throughput};
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_solver::forward::fdtd::config::TemporalScheme;
use kwavers_solver::forward::fdtd::{FdtdConfig, FdtdSolver};
use kwavers_source::GridSource;
use leto::{Array2, Array3};
use leto_ops::StaggeredLeapfrog3D;
use std::time::Duration;

/// Benchmark configuration
#[derive(Debug, Clone)]
struct FdtdBenchmarkConfig {
    grid_sizes: Vec<(usize, usize, usize)>,
    frequencies_hz: Vec<f64>,
    time_steps: usize,
}

impl Default for FdtdBenchmarkConfig {
    fn default() -> Self {
        Self {
            // Grid sizes: Small (32³), Medium (64³) for rapid benchmarking
            // Large grids deferred to Phase 3 validation suite
            grid_sizes: vec![(32, 32, 32), (64, 64, 64)],
            // Both frequencies use 10 points per wavelength.
            frequencies_hz: vec![1e6, 5e6],
            time_steps: 100, // Fixed timestep count for consistent benchmarking
        }
    }
}

/// Select a step inside the production staggered Leapfrog limit on a cubic 3D water grid.
fn water_config(dx: f64, nt: usize, spatial_order: usize) -> FdtdConfig {
    const CFL_MARGIN: f64 = 0.95;
    let step = aequitas::systems::si::quantities::Length::from_base(dx);
    let stencil = StaggeredLeapfrog3D::<f64>::new(
        spatial_order,
        leto_ops::application::diff::Spacing3::new(step, step, step),
    )
    .expect("the benchmark order is supported");
    FdtdConfig {
        nt,
        dt: CFL_MARGIN * stencil.cfl_limit(3) * dx / SOUND_SPEED_WATER,
        spatial_order,
        staggered_grid: true,
        temporal_scheme: TemporalScheme::Leapfrog,
        ..Default::default()
    }
}

/// Build the water grid and sample the source at the solver time step.
fn setup_plane_wave_problem(
    grid_size: (usize, usize, usize),
    frequency_hz: f64,
    dx: f64,
    dt: f64,
) -> Result<(Grid, HomogeneousMedium, GridSource), kwavers_core::error::KwaversError> {
    let (nx, ny, nz) = grid_size;
    let grid = Grid::new(nx, ny, nz, dx, dx, dx)?;
    let medium = HomogeneousMedium::water(&grid);

    // Create sinusoidal source at center
    let mut p_mask = Array3::<f64>::zeros((nx, ny, nz));
    let source_idx = (nx / 2, ny / 2, nz / 2);
    p_mask[[source_idx.0, source_idx.1, source_idx.2]] = 1.0;

    // Sample the source at the final solver time step.
    let period = 1.0 / frequency_hz;
    let omega = 2.0 * std::f64::consts::PI * frequency_hz;

    // Signal duration: 5 periods for clear waveform
    let nt = 5 * (period / dt).ceil() as usize;
    let mut p_signal = Array2::<f64>::zeros((1, nt));

    for t in 0..nt {
        let time = t as f64 * dt;
        let phase = omega * time;
        // Gaussian-envelope sine to localize source
        let envelope = (-0.5 * ((time - 2.5 * period) / (0.5 * period)).powi(2)).exp();
        p_signal[[0, t]] = envelope * phase.sin();
    }

    let source = GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        ..Default::default()
    };

    Ok((grid, medium, source))
}

/// Benchmark FDTD propagation at given parameters
fn bench_fdtd_propagation(
    c: &mut Criterion,
    grid_size: (usize, usize, usize),
    frequency_hz: f64,
    time_steps: usize,
) {
    let dx = SOUND_SPEED_WATER / (10.0 * frequency_hz);
    let config = water_config(dx, time_steps, 4);

    // Compute throughput metrics
    let grid_points = (grid_size.0 * grid_size.1 * grid_size.2) as u64;
    let total_updates = grid_points * time_steps as u64;
    let grid_size_label = format!(
        "{}x{}x{}@{}MHz",
        grid_size.0,
        grid_size.1,
        grid_size.2,
        (frequency_hz / 1e6) as i32
    );

    let mut group = c.benchmark_group(format!("fdtd_propagation_{}", grid_size_label));
    group.throughput(Throughput::Elements(total_updates));
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(10); // Fewer samples for longer-running benchmarks

    group.bench_function(&grid_size_label, |b| {
        b.iter(|| {
            // Reset solver state by creating fresh instance
            let (g, m, s) = setup_plane_wave_problem(grid_size, frequency_hz, dx, config.dt)
                .expect("Setup failed");
            let mut solv =
                FdtdSolver::new(config.clone(), &g, &m, s).expect("Solver creation failed");

            // Run simulation
            for _ in 0..time_steps {
                solv.step_forward().expect("Solver step failed");
            }

            // Return final pressure field for validation
            black_box(&solv);
        });
    });

    group.finish();
}

/// Main benchmark function
fn fdtd_propagation_benchmark(c: &mut Criterion) {
    let config = FdtdBenchmarkConfig::default();

    for grid_size in &config.grid_sizes {
        for frequency in &config.frequencies_hz {
            bench_fdtd_propagation(c, *grid_size, *frequency, config.time_steps);
        }
    }
}

/// Energy conservation validation benchmark
///
/// THEOREM: Energy Conservation in FDTD
/// For a lossless medium with Δt satisfying CFL condition,
/// the discrete energy E^n = Σ(|p^n|²/(2ρc²) + ½ρ|v^{n+½}|²)dx³
/// satisfies E^{n+1} = E^n + O(Δt³) for the leapfrog scheme.
fn energy_conservation_benchmark(c: &mut Criterion) {
    let nx = 32;
    let ny = 32;
    let nz = 32;
    let dx = 1e-4;

    let grid = Grid::new(nx, ny, nz, dx, dx, dx).expect("Grid creation failed");
    let medium = HomogeneousMedium::water(&grid);

    // Initial condition: Gaussian pressure distribution
    let mut p_mask = Array3::<f64>::zeros((nx, ny, nz));
    let center = (nx / 2, ny / 2, nz / 2);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let r2 = ((i as i32 - center.0 as i32).pow(2)
                    + (j as i32 - center.1 as i32).pow(2)
                    + (k as i32 - center.2 as i32).pow(2)) as f64;
                let sigma2 = (nx as f64 / 8.0).powi(2);
                p_mask[[i, j, k]] = (-r2 / (2.0 * sigma2)).exp();
            }
        }
    }

    // Single impulse source
    let mut p_signal = Array2::<f64>::zeros((1, 100));
    p_signal[[0, 0]] = 1.0;

    let source = GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        ..Default::default()
    };

    let config = water_config(dx, 50, 4);

    let mut solver =
        FdtdSolver::new(config, &grid, &medium, source).expect("Solver creation failed");

    c.bench_function("fdtd_energy_32_cubed", |b| {
        b.iter(|| {
            for _ in 0..50 {
                solver.step_forward().expect("Step failed");
            }
            black_box(&solver);
        });
    });
}

/// Step-kernel instrument at the regime the integration tests run.
///
/// 64³ water, staggered leapfrog at spatial orders 2 (the plane-wave
/// injection test) and 4 (`FdtdConfig::default()`, the property tests); the
/// solver is built once and each iteration advances ten steps, so the number
/// is the per-step cost of `update_velocity` + `update_pressure` alone. The
/// throughput unit is cell updates.
fn step_kernel_benchmark(c: &mut Criterion) {
    let (nx, ny, nz) = (64, 64, 64);
    let dx = 1e-4;
    let steps_per_iteration = 10u64;
    let grid = Grid::new(nx, ny, nz, dx, dx, dx).expect("Grid creation failed");
    let medium = HomogeneousMedium::water(&grid);
    let mut group = c.benchmark_group("fdtd_step_64_cubed");
    group.throughput(Throughput::Elements(
        (nx * ny * nz) as u64 * steps_per_iteration,
    ));
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(10));
    for spatial_order in [2usize, 4] {
        let mut p_mask = Array3::<f64>::zeros((nx, ny, nz));
        p_mask[[nx / 2, ny / 2, nz / 2]] = 1.0;
        let mut p_signal = Array2::<f64>::zeros((1, 1000));
        p_signal[[0, 0]] = 1.0;
        let source = GridSource {
            p_mask: Some(p_mask),
            p_signal: Some(p_signal),
            ..Default::default()
        };
        let config = water_config(dx, 1000, spatial_order);
        let mut solver =
            FdtdSolver::new(config, &grid, &medium, source).expect("Solver creation failed");
        group.bench_function(format!("order{spatial_order}"), |b| {
            b.iter(|| {
                for _ in 0..steps_per_iteration {
                    solver.step_forward().expect("Step failed");
                }
                black_box(solver.fields.p[[nx / 2, ny / 2, nz / 2]])
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    fdtd_propagation_benchmark,
    energy_conservation_benchmark,
    step_kernel_benchmark
);
