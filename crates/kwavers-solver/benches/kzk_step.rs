//! One axial step of the Cartesian and the axisymmetric KZK march.
//!
//! The step's arithmetic does not branch on field values, so successive
//! iterations of one march cost the same.
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use kwavers_solver::forward::nonlinear::kzk::{
    CylindricalKZKConfig, CylindricalKZKSolver, DiffractionScheme, KZKConfig, KZKSolver,
};
use leto::{Array1, Array2};
use std::time::Duration;

const FREQUENCY: f64 = 1.0e6;

fn kzk_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("kzk_step");
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));

    let (n, nt) = (64, 256);
    group.throughput(Throughput::Elements((n * n * nt) as u64));
    for scheme in [DiffractionScheme::Parabolic, DiffractionScheme::WideAngle] {
        group.bench_function(format!("{scheme:?}_{n}x{n}x{nt}"), |b| {
            let mut solver = KZKSolver::new(KZKConfig {
                nx: n,
                ny: n,
                nt,
                diffraction_scheme: scheme,
                ..KZKConfig::default()
            })
            .expect("valid Cartesian march");
            let centre = (n as f64 - 1.0) / 2.0;
            let source = Array2::from_shape_fn([n, n], |[i, j]| {
                let r2 = (i as f64 - centre).powi(2) + (j as f64 - centre).powi(2);
                1.0e5 * (-r2 / 100.0).exp()
            });
            solver.set_source(source, FREQUENCY);
            b.iter(|| solver.step());
        });
    }

    let (nr, nt) = (256, 1000);
    group.throughput(Throughput::Elements((nr * nt) as u64));
    group.bench_function(format!("cylindrical_{nr}x{nt}"), |b| {
        let mut solver = CylindricalKZKSolver::new(CylindricalKZKConfig {
            nr,
            nt,
            ..CylindricalKZKConfig::default()
        })
        .expect("valid axisymmetric march");
        let source = Array1::from_shape_fn([nr], |[i]| 1.0e5 * (-(i as f64 / 40.0).powi(2)).exp());
        solver.set_source(source, FREQUENCY);
        b.iter(|| solver.step());
    });
    group.finish();
}

criterion_group!(benches, kzk_step);
criterion_main!(benches);
