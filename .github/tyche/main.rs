use mnemosyne::counting::{CountingAllocator, measure};
use std::{alloc::System, hint::black_box, io::Write, time::Instant};

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

use kwavers_analysis::signal_processing::triplet_pulse_metrics::{
    DeclaredNoiseFloor, KujiFilterShape, add_declared_noise_to_rf,
};
use leto::Array2;

fn main() {
    let mut input = Array2::<f64>::zeros([65, 2048]);
    for row in 0..65 {
        input[[row, 19]] = row as f64 / 64.0;
    }
    let run = |seed| {
        add_declared_noise_to_rf(
            input.view(),
            1e-8,
            3e6,
            KujiFilterShape::KujiRaisedCosine,
            true,
            1.0,
            &DeclaredNoiseFloor {
                inband_snr_db: 33.0,
                seed,
            },
        )
        .unwrap()
    };
    if std::env::args().nth(1).is_some() {
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());
        for seed in [0, 42, u64::MAX] {
            let rf = run(seed);
            for &x in rf.as_slice().unwrap() {
                assert!(x.is_finite());
                out.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        return;
    }

    black_box(run(1));
    let (elapsed, counts) = measure(|| {
        let start = Instant::now();
        for seed in 2..6 {
            black_box(run(black_box(seed)));
        }
        start.elapsed()
    });
    println!(
        "{} {} {} {}",
        elapsed.as_nanos(),
        counts.allocations,
        counts.reallocations,
        counts.bytes_allocated
    );
}
