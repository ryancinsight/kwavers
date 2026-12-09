// benches/physics_benchmarks.rs
use criterion::{black_box, criterion_group, Criterion};
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;

fn grid_creation_benchmark(c: &mut Criterion) {
    c.bench_function("grid_creation", |b| {
        b.iter(|| {
            let grid = Grid::new(64, 64, 64, 1e-4, 1e-4, 1e-4);
            black_box(grid)
        })
    });
}

fn medium_creation_benchmark(c: &mut Criterion) {
    c.bench_function("medium_creation", |b| {
        b.iter(|| {
            let grid = Grid::new(64, 64, 64, 1e-4, 1e-4, 1e-4)
                .expect("Grid creation should succeed for valid parameters");
            let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.1, 1.0, &grid);
            black_box(medium)
        })
    });
}

// Ordinary-range comparison against the pre-typing, conventional-unit
// arithmetic. The historical reference is benchmark-only, not a second
// production implementation. Inputs are allocated and converted before timing.
fn legacy_tib(samples: &[[f64; 3]], aperture_cm: f64) -> f64 {
    let cutoff = aperture_cm * 1.5;
    let mut best: Option<([f64; 3], f64)> = None;
    for &sample in samples {
        let [depth, power, intensity] = sample;
        for value in sample {
            assert!(value.is_finite() && value >= 0.0);
        }
        if depth < cutoff {
            continue;
        }
        let strength = power.sqrt() * intensity.sqrt();
        if best.is_none_or(|(previous, previous_strength)| {
            strength > previous_strength || (strength == previous_strength && depth < previous[0])
        }) {
            best = Some((sample, strength));
        }
    }
    let (sample, strength) = best.expect("benchmark has eligible depths");
    (strength / 50.0).min(sample[1] / 4.4)
}

fn thermal_index_benchmark(c: &mut Criterion) {
    use aequitas::systems::si::quantities::{Frequency, Intensity, Length, Power};
    use criterion::{BenchmarkId, Throughput};
    use kwavers_physics::analytical::safety::{
        thermal_index_bone_non_scanning, thermal_index_cranial, thermal_index_soft_tissue,
        BoneThermalDepthSample,
    };

    let power: Power = Power::from_base(0.21);
    let frequency: Frequency = Frequency::from_base(1_000_000.0);
    let aperture: Length = Length::from_base(0.01);
    let mut group = c.benchmark_group("thermal_index");
    group.bench_function("tis_typed", |b| {
        b.iter(|| {
            thermal_index_soft_tissue(black_box(power), black_box(frequency))
                .expect("valid TIS fixture")
        });
    });
    group.bench_function("tic_typed", |b| {
        b.iter(|| {
            thermal_index_cranial(black_box(power), black_box(aperture))
                .expect("valid TIC fixture")
        });
    });

    for size in [64_usize, 4096, 65_536] {
        let conventional: Vec<_> = (0..size)
            .map(|i| {
                [
                    1.0 + 2.0 * i as f64 / (size - 1) as f64,
                    4.4 + (i % 97) as f64,
                    25.0 + (i % 251) as f64,
                ]
            })
            .collect();
        let typed: Vec<_> = conventional
            .iter()
            .map(|&[depth, power, intensity]| BoneThermalDepthSample {
                depth: Length::from_base(depth * 0.01),
                derated_power: Power::from_base(power * 0.001),
                derated_ispta: Intensity::from_base(intensity * 10.0),
            })
            .collect();
        let expected = legacy_tib(&conventional, 1.0);
        let actual = thermal_index_bone_non_scanning(&typed, aperture)
            .expect("valid TIB fixture")
            .index;
        assert!((actual - expected).abs() <= 1e-12 * expected);
        group.throughput(Throughput::Elements(size as u64));
        group.bench_function(BenchmarkId::new("tib_legacy_reference", size), |b| {
            b.iter(|| legacy_tib(black_box(&conventional), black_box(1.0)));
        });
        group.bench_function(BenchmarkId::new("tib_typed", size), |b| {
            b.iter(|| {
                thermal_index_bone_non_scanning(black_box(&typed), black_box(aperture))
                    .expect("valid TIB fixture")
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    grid_creation_benchmark,
    medium_creation_benchmark,
    thermal_index_benchmark
);
