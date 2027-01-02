//! Single-threaded, paired signal, DAS and sensor probes for hosted CI.
//! The baseline source comes from the PR base SHA.
#![allow(dead_code)] // Compile complete production modules, including unused entry points.
#[path = "base/config.rs"]
mod config;
#[path = "base/window.rs"]
mod previous;
#[path = "base/previous_volume.rs"]
mod previous_volume;
#[path = "base/apodization.rs"]
mod volume;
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
fn sample<T>(make: &impl Fn() -> T, repeats: usize, (calls, bytes): (usize, usize)) -> f64 {
    let start = Instant::now();
    let before = (CALLS.load(Relaxed), BYTES.load(Relaxed));
    for _ in 0..repeats {
        black_box(make());
    }
    let nanos = start.elapsed().as_nanos() as f64;
    assert_eq!(CALLS.load(Relaxed) - before.0, repeats * calls);
    assert_eq!(BYTES.load(Relaxed) - before.1, repeats * bytes);
    nanos / repeats as f64
}

fn paired<T>(
    label: &str,
    base: impl Fn() -> T,
    head: impl Fn() -> T,
    repeats: usize,
    old_budget: (usize, usize),
    new_budget: (usize, usize),
) -> f64 {
    let mut ratios = [0.; 15];
    for (i, ratio) in ratios.iter_mut().enumerate() {
        let (old, new) = if i % 2 == 0 {
            (
                sample(&base, repeats, old_budget),
                sample(&head, repeats, new_budget),
            )
        } else {
            let new = sample(&head, repeats, new_budget);
            (sample(&base, repeats, old_budget), new)
        };
        *ratio = new / old;
        println!("{label} round={i} base_ns={old:.1} head_ns={new:.1}");
    }
    ratios.sort_by(f64::total_cmp);
    println!(
        "{label} allocations_bytes={old_budget:?}->{new_budget:?} median_head_over_base={:.4}",
        ratios[7]
    );
    ratios[7]
}

fn signal_budget() {
    use kwavers_signal::window::{get_win, SignalWindowType as New};
    use previous::SignalWindowType as Old;
    for (old, new, symmetric) in [
        (Old::Gaussian, New::Gaussian, true),
        (Old::Hamming, New::Hamming, false),
        (Old::Tukey { alpha: 0.5 }, New::Tukey { alpha: 0.5 }, true),
    ] {
        let base = || previous::get_win(black_box(old), 1024, black_box(symmetric));
        let head = || get_win(black_box(new), 1024, black_box(symmetric));
        assert_eq!(head().len(), 1024);
        for (a, b) in head().iter().zip(base()) {
            assert!((*a - b).abs() < 2e-15);
        }
        let ratio = paired(
            &format!("signal={new:?} symmetric={symmetric}"),
            base,
            head,
            256,
            (1, 8192),
            (1, 8192),
        );
        assert!(
            ratio <= 1.10,
            "signal generation regressed by more than 10%"
        );
    }
}

// Include the former DAS flattening copy in the baseline.
fn volume_budget() {
    let shape = (32, 32, 32);
    let w = config::Beamforming3dApodizationWindow::Gaussian { sigma: 0.4 };
    let base = || {
        let weights = previous_volume::create_apodization_weights(shape, black_box(&w));
        weights.iter().copied().collect::<Vec<_>>()
    };
    let head = || volume::create_apodization_weights(shape, black_box(&w)).into_vec();
    let expected = base();
    let actual = head();
    assert_eq!(expected.len(), actual.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((*a - b).abs() < 4e-7);
    }
    let bytes = 4 * actual.len();
    assert!(
        paired(
            "volume=32x32x32",
            base,
            head,
            16,
            (2, 2 * bytes),
            (1, bytes)
        ) <= 1.,
        "3D DAS weight setup regressed"
    );
}
fn main() {
    #[cfg(target_arch = "aarch64")]
    assert!(std::arch::is_aarch64_feature_detected!("neon"));
    signal_budget();
    volume_budget();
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
        let reference = base();
        let result = head();
        assert_eq!(reference.shape(), result.shape());
        for (&a, &b) in reference.iter().zip(result.iter()) {
            assert!((a - b).abs() <= 2e-15 * (n + points) as f64);
        }
        let bytes = 8 * n * points;
        let ratio = paired(
            &format!("sensor_rows={n} points={points}"),
            base,
            head,
            16,
            (2, bytes + 8 * n),
            (1, bytes),
        );
        assert!(ratio <= 1.0, "sensor weighting regressed");
    }
}
