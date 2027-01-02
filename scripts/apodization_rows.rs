//! Single-threaded, paired production sensor-row probe for hosted CI.
//! The baseline signal module comes from the PR base SHA.
#[path = "base/window.rs"]
mod previous;
use aequitas::systems::si::quantities::Frequency;
use kwavers_receiver::array::{Position, Sensor, SensorArray, SensorArrayGeometry};
use kwavers_transducer::beamforming::{BeamformerWindowType, SensorBeamformer};
use leto::Array2;
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Count;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Count = Count;
// SAFETY: all requests and layouts are forwarded unchanged to System.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size(), Relaxed);
        // SAFETY: layout was provided by the caller.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: p and layout belong to the matching System allocation.
        unsafe { System.dealloc(p, layout) }
    }
}
fn sample(make: &impl Fn() -> Array2<f64>, n: usize, points: usize, baseline: bool) -> f64 {
    let repeats = 16;
    let start = Instant::now();
    let before = (CALLS.load(Relaxed), BYTES.load(Relaxed));
    for _ in 0..repeats {
        black_box(make());
    }
    let nanos = start.elapsed().as_nanos() as f64;
    let extra = usize::from(baseline);
    assert_eq!(CALLS.load(Relaxed) - before.0, repeats * (1 + extra));
    assert_eq!(
        BYTES.load(Relaxed) - before.1,
        repeats * 8 * n * (points + extra)
    );
    nanos / repeats as f64
}
fn main() {
    #[cfg(target_arch = "aarch64")]
    assert!(std::arch::is_aarch64_feature_detected!("neon"));
    for (n, points) in [(64, 257), (128, 1024)] {
        let sensors = (0..n)
            .map(|i| {
                Sensor::new(
                    i,
                    Position {
                        x: i as f64 * 0.001,
                        y: 0.0,
                        z: 0.0,
                    },
                )
            })
            .collect();
        let array = SensorArray::new(sensors, 1540., SensorArrayGeometry::Linear);
        let beam = SensorBeamformer::new(array, Frequency::from_base(1e6));
        let delays = Array2::from_shape_fn((n, points), |[i, j]| (i + j + 1) as f64);
        let base = || {
            let gains = previous::get_win(previous::SignalWindowType::Hann, n, true);
            let mut out = black_box(&delays).clone();
            for j in 0..points {
                for (i, g) in gains.iter().enumerate() {
                    out[[i, j]] *= g;
                }
            }
            out
        };
        let head = || {
            beam.apply_windowing(black_box(&delays), black_box(BeamformerWindowType::Hanning))
                .unwrap()
        };
        assert_eq!(base().as_slice().unwrap(), head().as_slice().unwrap());
        let mut ratios = [0.; 15];
        for (i, ratio) in ratios.iter_mut().enumerate() {
            let (old, new) = if i % 2 == 0 {
                (
                    sample(&base, n, points, true),
                    sample(&head, n, points, false),
                )
            } else {
                let new = sample(&head, n, points, false);
                (sample(&base, n, points, true), new)
            };
            *ratio = new / old;
            println!("sensor_rows={n} points={points} round={i} base_ns={old:.1} head_ns={new:.1}");
        }
        ratios.sort_by(f64::total_cmp);
        println!(
            "sensor_rows={n} points={points} allocations=1 bytes={} median_head_over_base={:.4}",
            8 * n * points,
            ratios[7]
        );
        assert!(ratios[7] <= 1.0, "sensor weighting regressed");
    }
}
