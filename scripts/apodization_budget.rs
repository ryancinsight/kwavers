//! Single-threaded release probe. CI supplies the base revision as a module.
#[path = "base/apodization.rs"]
mod baseline;

use kwavers_math::ApodizationType as Window;
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Counter = Counter;

// SAFETY: all storage and lifetime operations are forwarded unchanged to System.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size(), Relaxed);
        // SAFETY: layout comes directly from the caller.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: matching allocation and layout from System.
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn sample(n: usize, make: impl Fn() -> Vec<f64>) -> f64 {
    let repeats = 262_144 / n;
    let start = Instant::now();
    let calls = CALLS.load(Relaxed);
    let bytes = BYTES.load(Relaxed);
    for _ in 0..repeats {
        black_box(make());
    }
    let elapsed = start.elapsed();
    assert_eq!(CALLS.load(Relaxed) - calls, repeats);
    assert_eq!(BYTES.load(Relaxed) - bytes, 8 * n * repeats);
    elapsed.as_secs_f64() * 1e9 / (n * repeats) as f64
}

fn main() -> io::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("weights") {
        let mut out = io::BufWriter::new(io::stdout().lock());
        for n in [1, 2, 3, 8, 9, 31, 64, 127, 256, 1024, 4097, 65536] {
            for beta in [0.0, 5.0, 8.6, 14.0] {
                let kind = Window::Kaiser { beta };
                let values = kind.weight_vector(n);
                let before = CALLS.load(Relaxed);
                let weight = kind.evaluator(n);
                for (i, v) in values.iter().enumerate() {
                    assert_eq!(v.to_bits(), weight(i.min(n - 1 - i)).to_bits());
                    assert!((v - kind.weights(i, n)).abs() < 1e-12);
                }
                assert_eq!(CALLS.load(Relaxed), before);
                for v in values {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
        }
        return out.flush();
    }
    for n in [64, 256, 1024, 4096] {
        let base = || {
            let kind = black_box(baseline::ApodizationType::Kaiser { beta: 8.6 });
            (0..n).map(|i| kind.weights(i, n)).collect()
        };
        let head = || black_box(Window::Kaiser { beta: 8.6 }).weight_vector(n);
        sample(n, base);
        sample(n, head);
        let mut ratios = [0.0; 17];
        for (i, ratio) in ratios.iter_mut().enumerate() {
            let (old, new) = if i % 2 == 0 {
                (sample(n, base), sample(n, head))
            } else {
                let new = sample(n, head);
                (sample(n, base), new)
            };
            *ratio = new / old;
            println!("n={n} round={i} base_ns_per_element={old:.4} head_ns_per_element={new:.4}");
        }
        ratios.sort_by(f64::total_cmp);
        println!(
            "n={n} median_paired_ratio={:.4} allocations=1 bytes={}",
            ratios[8],
            8 * n
        );
    }
    Ok(())
}
