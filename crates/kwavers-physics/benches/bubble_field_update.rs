//! Cost of one secondary Bjerknes coupling pass, `BubbleField::secondary_pressures`,
//! the O(N²) pair sum that `BubbleField::update` evaluates every step.
//!
//! 1024 bubbles with distinct wall motion on a 20 µm lattice inside a 16³
//! grid; with threshold 0 every pair enters the sum.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use kwavers_physics::acoustics::bubble_dynamics::{BubbleField, BubbleParameters, BubbleState};

const N: usize = 16;
const BUBBLES: usize = 1024;

fn coupling_pass(c: &mut Criterion) {
    let params = BubbleParameters {
        r0: 1e-6,
        ..Default::default()
    };
    let mut field = BubbleField::with_spacing((N, N, N), params.clone(), (2e-5, 2e-5, 2e-5));
    field.coupling_threshold = 0.0;
    for n in 0..BUBBLES {
        let mut state = BubbleState::new(&params);
        state.wall_velocity = (n as f64 * 0.37).sin();
        state.wall_acceleration = 1e6 * (n as f64 * 0.11).cos();
        field.add_bubble(n % N, (n / N) % N, (n / (N * N)) % N, state);
    }

    c.bench_function("bubble_field_secondary_pressures_1024", |b| {
        b.iter(|| black_box(black_box(&field).secondary_pressures()).len());
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20);
    targets = coupling_pass
}
criterion_main!(benches);
