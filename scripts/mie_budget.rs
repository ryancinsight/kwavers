//! Run as a single-threaded release example, outside the test harness.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static HEAP: Counter = Counter;
// SAFETY: each operation forwards its original pointer and layout to System.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size(), Relaxed);
        // SAFETY: the caller supplies a valid layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: System allocated this pointer with the given layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

mod baseline {
    include!(concat!(env!("OUT_DIR_MIE"), "/mie_baseline.rs"));
}
use kwavers_solver::inverse::pinn::ml::cavitation_coupled::mie_backscatter_form_function as candidate;
type Kernel = fn(f32, f32, f32, f32, f32) -> eunomia::Complex<f32>;

type Inputs = [f32; 5];

fn inputs<const CLOSE: bool>(x: f32) -> Inputs {
    if CLOSE {
        [x, x.next_up(), 1000.0, 1000.0_f32.next_up(), 1.0]
    } else {
        [x, 4.3 * x, 1000.0, 1.2, 1.0]
    }
}

fn sample<T: Copy>(f: Kernel, args: impl Fn(T) -> Inputs, xs: &[T], repeat: usize) -> f64 {
    let calls = CALLS.load(Relaxed);
    let bytes = BYTES.load(Relaxed);
    let start = Instant::now();
    for _ in 0..repeat {
        for &x in xs {
            let [x, y, l, d, r] = args(black_box(x));
            black_box(f(x, y, l, d, r));
        }
    }
    let elapsed = start.elapsed();
    let delta = (CALLS.load(Relaxed) - calls, BYTES.load(Relaxed) - bytes);
    assert_eq!(delta, (0, 0), "heap allocation in Mie loop");
    elapsed.as_secs_f64() * 1e9 / (xs.len() * repeat) as f64
}

fn compare<T: Copy>(args: impl Fn(T) -> Inputs + Copy, name: &str, xs: &[T], repeat: usize) {
    let old = baseline::mie_backscatter_form_function;
    for &x in xs {
        let [x, y, l, d, r] = args(x);
        let z = candidate(x, y, l, d, r);
        assert!(
            z.re.is_finite() && z.im.is_finite(),
            "nonfinite output at {x}"
        );
    }
    sample(old, args, xs, 10);
    sample(candidate, args, xs, 10);
    let mut base = [0.0; 15];
    let mut head = base;
    let mut ratios = base;
    for k in 0..base.len() {
        if k % 2 == 0 {
            base[k] = sample(old, args, xs, repeat);
            head[k] = sample(candidate, args, xs, repeat);
        } else {
            head[k] = sample(candidate, args, xs, repeat);
            base[k] = sample(old, args, xs, repeat);
        }
        ratios[k] = head[k] / base[k];
    }
    for a in [&mut base, &mut head, &mut ratios] {
        a.sort_unstable_by(f64::total_cmp);
    }
    println!(
        "{name} base_ns={:.2} candidate_ns={:.2} paired_ratio={:.4} allocations=0 bytes=0",
        base[7], head[7], ratios[7]
    );
}

fn main() {
    let mode = std::env::args().nth(1);
    if mode.as_deref() == Some("--spherical") {
        use kwavers_math::{spherical_bessel_j, spherical_bessel_j_sequence, spherical_bessel_y};
        use std::io::BufRead;
        for line in std::io::stdin().lock().lines() {
            let x: f64 = line.expect("input").parse().expect("positive argument");
            let mut orders = [0.0; 41];
            let before = (CALLS.load(Relaxed), BYTES.load(Relaxed));
            spherical_bessel_j_sequence(x, &mut orders);
            assert_eq!((CALLS.load(Relaxed), BYTES.load(Relaxed)), before);
            for (n, seq) in orders.into_iter().enumerate() {
                let before = (CALLS.load(Relaxed), BYTES.load(Relaxed));
                let j = spherical_bessel_j(n, x);
                let y = spherical_bessel_y(n, x);
                assert_eq!((CALLS.load(Relaxed), BYTES.load(Relaxed)), before);
                println!("{j:e} {y:e} {seq:e}");
            }
        }
        return;
    }
    // Use a fresh process per kernel for peak RSS. Timing comparisons
    // still alternate both kernels in the same process below.
    if let Some(which @ ("--memory-base" | "--memory-head")) = mode.as_deref() {
        let f: Kernel = if which == "--memory-base" {
            baseline::mie_backscatter_form_function
        } else {
            candidate
        };
        let sizes = [1e-6, 0.1, 0.5, 2., 8., 16., 50., 117., 118., 125.];
        sample(f, inputs::<false>, &sizes, 250);
        sample(f, inputs::<true>, &sizes, 250);
        println!("{which} calls=5000 allocations=0 bytes=0");
        return;
    }
    if let Some(which @ ("--oracle" | "--oracle-base" | "--physical")) = mode.as_deref() {
        let evaluate: Kernel = if which == "--oracle" {
            candidate
        } else {
            baseline::mie_backscatter_form_function
        };
        use std::io::BufRead;
        let rows = std::io::stdin().lock().lines().map(|line| {
            let line = line.expect("reference input");
            let mut fields = line
                .split_ascii_whitespace()
                .map(|x| x.parse::<f32>().expect("binary32 value"));
            let row: Inputs = std::array::from_fn(|_| fields.next().expect("five Mie inputs"));
            assert!(fields.next().is_none());
            row
        });
        if which == "--physical" {
            let cases: Vec<_> = rows.collect();
            assert_eq!(cases.len(), 60);
            for _ in 0..5 {
                compare(std::convert::identity, "physical", &cases, 100);
            }
            return;
        }
        for [x, y, l, d, r] in rows {
            let before = (CALLS.load(Relaxed), BYTES.load(Relaxed));
            let v = evaluate(x, y, l, d, r);
            assert_eq!((CALLS.load(Relaxed), BYTES.load(Relaxed)), before);
            println!("{} {}", v.re.to_bits(), v.im.to_bits());
        }
        return;
    }
    compare(
        inputs::<false>,
        "small",
        &[1e-6, 0.001, 0.01, 0.1, 0.2, 0.5],
        1000,
    );
    compare(
        inputs::<false>,
        "mixed",
        &[
            0.001, 0.01, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0,
        ],
        500,
    );
    compare(
        inputs::<false>,
        "high_order",
        &[16., 32., 50., 95., 117.],
        40,
    );
    compare(inputs::<false>, "scalar_fallback", &[118., 120., 125.], 12);
    compare(
        inputs::<true>,
        "weak_contrast",
        &[0.5, 1., 10., 40., 117., 118.],
        50,
    );
}
