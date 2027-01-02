// Standalone instrument. No global allocator or unsafe code enters either library.
use kwavers_transducer::flexible::calibration::{Instant as Stamp, Length, Point, Position, Time};
use kwavers_transducer::flexible::CalibrationManager;
fn at(t: f64) -> Stamp<f64> {
    Stamp::new(Time::from_base(t)).expect("finite")
}
fn origin() -> Point {
    [Position::from_base(0.0); 3]
}
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
use tyche_core::uncertainty::kalman::si::{
    AccelerationVariance, Area, AxisCovariance, CrossCovariance, Motion, Velocity, VelocityVariance,
};
use tyche_core::uncertainty::kalman::{ConstantVelocityKalman, ConstantVelocityKalmanConfig};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
struct Count;
// SAFETY: forwards each layout and pointer unchanged to System. Counters do not allocate.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static COUNT: Count = Count;
fn start() {
    ALLOCS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
}
fn end() -> (usize, usize) {
    (ALLOCS.load(Relaxed), BYTES.load(Relaxed))
}

fn benchmark(reuse: bool) {
    println!(
        "elements,median_ns,p90_ns,init_allocs,init_bytes,frame_allocs,frame_bytes,core_allocs,core_bytes"
    );
    for n in [1usize, 8, 32, 128, 256, 512, 1024, 2048, 4096] {
        let mut manager = CalibrationManager::new();
        let mut frame = vec![origin(); n];
        frame[0][1] = Position::from_base(0.001);
        let mut output = vec![origin(); n];

        let mut epoch = 0u32;
        let mut run = |manager: &mut CalibrationManager| {
            epoch += 1;
            if reuse {
                manager
                    .process_external_tracking_into(
                        black_box(&frame),
                        Length::from_base(0.0001),
                        at(f64::from(epoch) * 0.01),
                        &mut output,
                    )
                    .expect("valid");
                black_box(&output);
            } else {
                black_box(
                    manager
                        .process_external_tracking(
                            black_box(&frame),
                            Length::from_base(0.0001),
                            at(f64::from(epoch) * 0.01),
                        )
                        .expect("valid"),
                );
            }
            manager.data.geometry_history.clear();
        };
        start();
        run(&mut manager);
        let initial = end();
        start();
        run(&mut manager);
        let steady = end();
        let mut p = AxisCovariance::new(
            Area::from_base(1.0),
            CrossCovariance::from_base(0.0),
            VelocityVariance::from_base(1.0),
        )
        .expect("initial");
        let mut tracks = vec![
            Motion {
                position: origin(),
                velocity: [Velocity::from_base(0.0); 3]
            };
            n
        ];
        start();
        for _ in 0..100 {
            let plan = p
                .step(
                    Time::from_base(0.01),
                    AccelerationVariance::from_base(0.01),
                    Area::from_base(1e-8),
                )
                .expect("model");
            for m in &mut tracks {
                *m = plan
                    .apply(*m, black_box([0.1, 0.2, 0.3].map(Position::from_base)))
                    .expect("state");
            }
            p = plan.posterior();
        }
        black_box(&tracks);
        let kernel = end();
        assert_eq!(kernel, (0, 0));
        let expected = if reuse { (2, 32 * n) } else { (3, 56 * n) };
        assert_eq!(
            steady, expected,
            "no warm allocations beyond history and requested output"
        );
        assert!(
            steady.1 <= 128 * n + 4096 && initial.1 <= 256 * n + 8192,
            "allocation regression"
        );
        if reuse {
            assert!(
                steady.1 <= 32 * n + 4096,
                "warm frame should allocate only the snapshot payload and array metadata"
            );
        }
        let reps = 200_000 / (n + 32);
        let mut samples = Vec::new();
        for _ in 0..21 {
            let clock = Instant::now();
            for _ in 0..reps {
                run(&mut manager);
            }
            samples.push(clock.elapsed().as_nanos() as f64 / reps as f64);
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{n},{:.1},{:.1},{},{},{},{},{},{}",
            samples[10], samples[18], initial.0, initial.1, steady.0, steady.1, kernel.0, kernel.1
        );
    }
    if reuse {
        // Consecutive independent size sweeps can see different CPU load.
        // Keep the limits while measuring adjacent batches in alternating order.
        paired_scaling(2048, 3.35);
        paired_scaling(256, 32.0);
    }
}

fn stream_batch(n: usize) -> impl FnMut() -> f64 {
    let mut manager = CalibrationManager::new();
    let frame = vec![origin(); n];
    let mut output = vec![origin(); n];
    let mut tick = 0u32;
    let reps = 262144 / n;
    move || {
        let clock = Instant::now();
        for _ in 0..reps {
            tick += 1;
            manager
                .process_external_tracking_into(
                    black_box(&frame),
                    Length::from_base(0.0001),
                    at(f64::from(tick) * 0.01),
                    &mut output,
                )
                .expect("tracking");
            black_box(&output);
            manager.data.geometry_history.clear();
        }
        clock.elapsed().as_secs_f64() / reps as f64
    }
}

fn paired_scaling(n: usize, limit: f64) {
    let mut small = stream_batch(n);
    let mut large = stream_batch(4096);
    small();
    large();
    let mut ratios = [0.0; 31];
    for (index, ratio) in ratios.iter_mut().enumerate() {
        let (a, b) = if index % 2 == 0 {
            (small(), large())
        } else {
            let b = large();
            (small(), b)
        };
        *ratio = b / a;
    }
    ratios.sort_by(f64::total_cmp);
    eprintln!(
        "4096/{n} paired median ratio {:.3} (limit {limit})",
        ratios[15]
    );
    assert!(
        ratios[15] < limit,
        "tracking scaling regression at 4096 elements"
    );
}

fn trace() {
    const N: usize = 4;
    let mut manager = CalibrationManager::new();
    let cfg = ConstantVelocityKalmanConfig::try_new(0.01, 1.0, 1.0).expect("config");
    let mut filters =
        [ConstantVelocityKalman::try_new([0.0_f64; 3], [0.0; 3], cfg).expect("identity"); N];
    let mut last = 0.0;
    let mut output = vec![origin(); N];
    for line in std::io::stdin().lines() {
        let line = line.expect("input");
        let data: Vec<f64> = line
            .split_whitespace()
            .map(|s| s.parse().expect("number"))
            .collect();
        let (time, sigma) = (data[0], data[1]);
        let mut frame = vec![origin(); N];
        for i in 0..N {
            let values = std::array::from_fn(|j| {
                frame[i][j] = Position::from_base(data[2 + i * 3 + j]);
                frame[i][j].into_base()
            });
            filters[i]
                .step(time - last, values, sigma * sigma)
                .expect("step");
        }
        manager
            .process_external_tracking_into(&frame, Length::from_base(sigma), at(time), &mut output)
            .expect("frame");
        for (i, filter) in filters.iter().enumerate() {
            for axis in 0..3 {
                assert_eq!(
                    filter.position()[axis].to_bits(),
                    output[i][axis].into_base().to_bits()
                );
            }
            for x in filter.position().iter().chain(filter.velocity()) {
                print!("{x:.17e} ");
            }
        }
        for x in filters[0].covariance().rows().iter().flatten() {
            print!("{x:.17e} ");
        }
        println!();
        last = time;
        manager.data.geometry_history.clear();
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("trace") {
        trace()
    } else {
        benchmark(std::env::args().nth(1).as_deref() != Some("owned"))
    }
}
