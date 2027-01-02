//! Critical path performance benchmarks for Kwavers
//!
//! **Purpose**: Establish baseline performance metrics for optimization tracking
//! **Methodology**: Criterion statistical benchmarking with confidence intervals
//! **Literature**: Shewhart (1931) Statistical Quality Control
//!
//! **Design Rationale (CoT-ToT-GoT)**:
//! - CoT: Benchmark creation → execution → analysis → baseline establishment
//! - ToT: Branch on measurement strategies (wall time ✅ vs cycles ❌ vs instructions ❌)
//! - GoT: Connect performance metrics across modules for holistic optimization

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use kwavers_grid::Grid;
use kwavers_medium::{CoreMedium, HomogeneousMedium};
use kwavers_solver::forward::viscoacoustic::{ViscoacousticGrid, ViscoacousticMemorySolver};
use leto::Array3;
use leto_ops::{FiniteDifference3D, FiniteDifference3DScheme};
use std::f64::consts::TAU;

/// Benchmark FDTD finite difference operations (critical inner loop)
///
/// **Critical Path**: This is executed every timestep for every grid point
/// **Literature**: Taflove & Hagness (2005) "FDTD Computational Electromagnetics"
fn bench_fdtd_derivatives(c: &mut Criterion) {
    let mut group = c.benchmark_group("fdtd_derivatives");

    // Test different spatial orders (2nd, 4th, 6th).
    //
    // The three orders are one provider type parameterized by scheme, so the
    // per-order wrapper enum this benchmark used to carry is gone with the
    // per-order kwavers structs it dispatched over. The kernel measured here is
    // now `leto_ops::FiniteDifference3D`, so baselines recorded against the
    // former kwavers-local stencils are not comparable to these; the timed
    // region still covers one destination allocation plus one sweep, as before.
    for (order, scheme) in [
        (2, FiniteDifference3DScheme::CentralSecondOrder),
        (4, FiniteDifference3DScheme::CentralFourthOrder),
        (6, FiniteDifference3DScheme::CentralSixthOrder),
    ] {
        // Test different grid sizes (small, medium, large)
        for size in [32, 64, 128] {
            let _grid = Grid::new(size, size, size, 0.001, 0.001, 0.001).expect("Grid creation");
            let field = Array3::<f64>::ones((size, size, size));
            let spacing = aequitas::systems::si::quantities::Length::from_base(0.001);
            let op = FiniteDifference3D::new(
                scheme,
                leto_ops::application::diff::Spacing3::new(spacing, spacing, spacing),
            )
            .expect("Valid spacing");

            group.bench_with_input(
                BenchmarkId::new(format!("order_{order}"), size),
                &size,
                |b, _| {
                    b.iter(|| {
                        let mut deriv = Array3::<f64>::zeros((size, size, size));
                        op.apply_x_into(black_box(field.view()), &mut deriv.view_mut())
                            .expect("Derivative computation");
                        deriv
                    })
                },
            );
        }
    }

    group.finish();
}

/// Benchmark k-space operator computations
///
/// **Critical Path**: K-space operations required for PSTD and spectral methods
/// **Literature**: Cooley & Tukey (1965) "FFT Algorithm"
fn bench_kspace_operators(c: &mut Criterion) {
    let mut group = c.benchmark_group("kspace_operators");

    // Test different grid sizes
    for size in [32, 64, 128, 256] {
        let grid = Grid::new(size, size, size, 0.001, 0.001, 0.001).expect("Grid creation");

        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, _| {
            b.iter(|| {
                let kx = grid.compute_kx();
                let ky = grid.compute_ky();
                let kz = grid.compute_kz();
                black_box((kx, ky, kz))
            })
        });
    }

    group.finish();
}

/// Benchmark grid indexing and coordinate conversion
///
/// **Rationale**: Index conversions happen frequently in source/sensor placement
fn bench_grid_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("grid_operations");

    let grid = Grid::new(128, 128, 128, 0.001, 0.001, 0.001).expect("Grid creation");

    // Benchmark indices to coordinates conversion
    group.bench_function("indices_to_coordinates", |b| {
        b.iter(|| {
            for i in (0..128).step_by(8) {
                for j in (0..128).step_by(8) {
                    for k in (0..128).step_by(8) {
                        let coords =
                            grid.indices_to_coordinates(black_box(i), black_box(j), black_box(k));
                        black_box(coords);
                    }
                }
            }
        })
    });

    // Benchmark coordinates to indices conversion
    group.bench_function("coordinates_to_indices", |b| {
        b.iter(|| {
            for x in [0.01, 0.05, 0.10] {
                for y in [0.01, 0.05, 0.10] {
                    for z in [0.01, 0.05, 0.10] {
                        let indices =
                            grid.coordinates_to_indices(black_box(x), black_box(y), black_box(z));
                        black_box(indices);
                    }
                }
            }
        })
    });

    // Benchmark physical property queries
    group.bench_function("physical_queries", |b| {
        b.iter(|| {
            let vol = grid.volume();
            let cell_vol = grid.cell_volume();
            let size = grid.physical_size();
            black_box((vol, cell_vol, size))
        })
    });

    group.finish();
}

/// Benchmark medium property access patterns
///
/// **Critical Path**: Medium properties accessed every cell every timestep
/// **Pattern**: Cache-friendly sequential access vs random access
fn bench_medium_access(c: &mut Criterion) {
    let mut group = c.benchmark_group("medium_access");

    let grid = Grid::new(64, 64, 64, 0.001, 0.001, 0.001).expect("Grid creation");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.1, 1.0, &grid);

    // Sequential access (cache-friendly)
    group.bench_function("sequential_access", |b| {
        b.iter(|| {
            let mut sum = 0.0;
            for i in 0..64 {
                for j in 0..64 {
                    for k in 0..64 {
                        sum += medium
                            .density(black_box(i), black_box(j), black_box(k))
                            .into_base();
                        sum += medium
                            .sound_speed(black_box(i), black_box(j), black_box(k))
                            .into_base();
                    }
                }
            }
            black_box(sum)
        })
    });

    // Strided access (cache-unfriendly)
    group.bench_function("strided_access", |b| {
        b.iter(|| {
            let mut sum = 0.0;
            for k in 0..64 {
                for j in 0..64 {
                    for i in 0..64 {
                        sum += medium
                            .density(black_box(i), black_box(j), black_box(k))
                            .into_base();
                        sum += medium
                            .sound_speed(black_box(i), black_box(j), black_box(k))
                            .into_base();
                    }
                }
            }
            black_box(sum)
        })
    });

    group.finish();
}

/// Benchmark array operations on 3D fields
///
/// **Critical Path**: Field updates happen every timestep
fn bench_field_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("field_operations");

    for size in [64, 128] {
        let mut field1 = Array3::<f64>::ones((size, size, size));
        let field2 = Array3::<f64>::ones((size, size, size));
        let scalar = 0.5;

        // Benchmark scalar multiplication
        group.bench_with_input(BenchmarkId::new("scalar_multiply", size), &size, |b, _| {
            b.iter(|| {
                for x in field1.iter_mut() {
                    *x *= black_box(scalar);
                }
            })
        });

        // Benchmark element-wise addition
        group.bench_with_input(BenchmarkId::new("element_add", size), &size, |b, _| {
            b.iter(|| {
                field1
                    .iter_mut()
                    .zip(field2.iter())
                    .for_each(|(a, &b)| *a += black_box(b));
            })
        });
    }

    group.finish();
}

/// Benchmark one viscoacoustic step across equal-volume dimensional regimes.
///
/// The one- and two-dimensional cases expose work performed for singleton
/// axes, while the fully active three-dimensional case is the regression
/// control. Solver construction and pressure initialization remain outside the
/// timed region.
fn bench_viscoacoustic_step(c: &mut Criterion) {
    const CELL_COUNT: usize = 4_096;
    const DX: f64 = 1.0e-4;
    const DT: f64 = 1.0e-8;
    const RHO: f64 = 1_000.0;
    const MODULUS: f64 = 2.25e9;

    let mut group = c.benchmark_group("viscoacoustic_step");
    for (label, shape) in [
        ("1d", [CELL_COUNT, 1, 1]),
        ("2d", [64, 64, 1]),
        ("3d", [16, 16, 16]),
        // 64³ holds 4 MB of complex scratch, past a private L2: the regime
        // where the derivative's traversal order meets memory bandwidth.
        ("3d_64", [64, 64, 64]),
    ] {
        let [nx, ny, nz] = shape;
        let mut solver = ViscoacousticMemorySolver::new(
            ViscoacousticGrid::new(nx, ny, nz, DX, DX, DX, DT),
            RHO,
            MODULUS,
            &[],
        )
        .expect("benchmark solver parameters are valid");
        let pressure = Array3::from_shape_fn((nx, ny, nz), |[x, y, z]| {
            let phase = x as f64 / nx as f64 + y as f64 / ny as f64 + z as f64 / nz as f64;
            (TAU * phase).sin()
        });
        solver
            .set_pressure(&pressure)
            .expect("benchmark pressure shape matches solver grid");
        solver.step();

        group.bench_function(label, |b| {
            b.iter(|| {
                black_box(&mut solver).step();
                black_box(solver.pressure()[[nx / 3, ny / 3, nz / 3]])
            })
        });
    }
    group.finish();
}

/// Benchmark one viscoacoustic step under a three-arm relaxation spectrum,
/// pairing the homogeneous constructor (spatially uniform coefficients) with
/// a heterogeneous control (per-voxel fields carrying the same spectrum).
/// The homogeneous path is the KW-VISCOACOUSTIC-UNIFORM-COEFFICIENTS target;
/// the heterogeneous control guards the general path against regression.
/// Construction and pressure initialization remain outside the timed region.
fn bench_viscoacoustic_relaxation(c: &mut Criterion) {
    const CELL_COUNT: usize = 4_096;
    const DX: f64 = 1.0e-4;
    const DT: f64 = 1.0e-8;
    const RHO: f64 = 1_000.0;
    const MODULUS: f64 = 2.25e9;
    const ARMS: [(f64, f64); 3] = [(1.5e8, 3.2e-7), (8.0e7, 8.0e-8), (2.2e8, 1.3e-6)];

    let mut group = c.benchmark_group("viscoacoustic_relaxation");
    for (label, shape) in [
        ("1d", [CELL_COUNT, 1, 1]),
        ("2d", [64, 64, 1]),
        ("3d", [16, 16, 16]),
    ] {
        let [nx, ny, nz] = shape;
        let homogeneous = ViscoacousticMemorySolver::new(
            ViscoacousticGrid::new(nx, ny, nz, DX, DX, DX, DT),
            RHO,
            MODULUS,
            &ARMS,
        )
        .expect("benchmark homogeneous solver parameters are valid");
        let pressure = Array3::from_shape_fn((nx, ny, nz), |[x, y, z]| {
            let phase = x as f64 / nx as f64 + y as f64 / ny as f64 + z as f64 / nz as f64;
            (TAU * phase).sin()
        });
        let step_homogeneous = |solver: &mut ViscoacousticMemorySolver| {
            solver
                .set_pressure(&pressure)
                .expect("benchmark pressure shape matches solver grid");
            solver.step();
        };
        group.bench_function(BenchmarkId::new("homogeneous_3arm", label), |b| {
            b.iter_batched(
                || homogeneous.clone(),
                |mut solver| {
                    step_homogeneous(&mut solver);
                    black_box(solver.pressure()[[nx / 3, ny / 3, nz / 3]])
                },
                criterion::BatchSize::SmallInput,
            )
        });

        // Heterogeneous control: the same spectrum carried by per-voxel fields
        // with a smooth 1% spatial modulation so the fields are not constant.
        let inv_rho = Array3::from_shape_fn((nx, ny, nz), |[x, _y, _z]| {
            1.0 / (RHO * (1.0 + 0.01 * (x as f64 / nx as f64).sin()))
        });
        let m_inf = Array3::from_shape_fn((nx, ny, nz), |[_x, y, _z]| {
            MODULUS * (1.0 + 0.01 * (y as f64 / ny as f64).cos())
        });
        let arm_fields: Vec<(Array3<f64>, Array3<f64>)> = ARMS
            .iter()
            .map(|&(dm, tau)| {
                let dm = Array3::from_shape_fn((nx, ny, nz), |[_x, _y, z]| {
                    dm * (1.0 + 0.01 * (z as f64 / nz as f64).sin())
                });
                let tau = Array3::from_shape_fn((nx, ny, nz), |[x, _y, _z]| {
                    tau * (1.0 + 0.01 * (x as f64 / nx as f64).cos())
                });
                (dm, tau)
            })
            .collect();
        let heterogeneous = ViscoacousticMemorySolver::new_heterogeneous(
            ViscoacousticGrid::new(nx, ny, nz, DX, DX, DX, DT),
            &inv_rho,
            &m_inf,
            &arm_fields,
        )
        .expect("benchmark heterogeneous solver parameters are valid");
        group.bench_function(BenchmarkId::new("heterogeneous_3arm", label), |b| {
            b.iter_batched(
                || heterogeneous.clone(),
                |mut solver| {
                    step_homogeneous(&mut solver);
                    black_box(solver.pressure()[[nx / 3, ny / 3, nz / 3]])
                },
                criterion::BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_fdtd_derivatives,
    bench_kspace_operators,
    bench_grid_operations,
    bench_medium_access,
    bench_field_operations,
    bench_viscoacoustic_step,
    bench_viscoacoustic_relaxation
);
criterion_main!(benches);
