//! Consumer regressions for Mnemosyne's per-thread measurement contract.
//!
//! Barriers open both windows before either allocates and keep them open until
//! both operations finish. A process-global delta therefore fails these exact
//! oracles regardless of thread scheduling. Each round trip acquires and
//! releases one `[u8; N]`, so its event counts are (1, 1, 0), its byte counts
//! are (N, N), and its retained bytes are zero.

use mnemosyne::counting::{measure, AllocationDelta, CountingAllocator};
use mnemosyne::Mnemosyne;
use std::hint::black_box;
use std::panic::{catch_unwind, resume_unwind};
use std::sync::Barrier;
use tracing::subscriber::DefaultGuard;
use tracing_subscriber::fmt::format::FmtSpan;

#[global_allocator]
static GLOBAL: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

fn trace_test() -> DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(FmtSpan::FULL)
            .finish(),
    )
}

fn round_trip<const N: usize>() -> usize {
    let buffer = black_box(Box::new([0x53_u8; N]));
    let checksum = buffer.iter().map(|&byte| usize::from(byte)).sum();
    drop(black_box(buffer));
    checksum
}

fn expected_delta<const N: usize>() -> AllocationDelta {
    AllocationDelta {
        allocations: 1,
        deallocations: 1,
        reallocations: 0,
        bytes_allocated: N,
        bytes_deallocated: N,
    }
}

fn overlapping_round_trip<const N: usize>(barrier: &Barrier) -> (usize, AllocationDelta) {
    // Darwin's pthread-backed Barrier initializes its Mutex/Condvar storage
    // on first use. Complete one rendezvous before either measurement opens,
    // so the exact oracle covers the buffers rather than synchronization setup.
    barrier.wait();
    measure(|| {
        barrier.wait();
        let checksum = round_trip::<N>();
        barrier.wait();
        checksum
    })
}

#[test]
fn overlapping_windows_report_only_their_own_thread() {
    let _subscriber = trace_test();
    let barrier = tracing::info_span!("arrange").in_scope(|| Barrier::new(2));
    let (small, large) = tracing::info_span!("act").in_scope(|| {
        std::thread::scope(|scope| {
            let small = scope.spawn(|| overlapping_round_trip::<127>(&barrier));
            let large = scope.spawn(|| overlapping_round_trip::<257>(&barrier));
            (
                small.join().expect("small measuring thread"),
                large.join().expect("large measuring thread"),
            )
        })
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(small, (127 * 0x53, expected_delta::<127>()));
        assert_eq!(large, (257 * 0x53, expected_delta::<257>()));
        assert_eq!(small.1.bytes_retained(), 0);
        assert_eq!(large.1.bytes_retained(), 0);
    });
}

#[test]
fn empty_window_excludes_an_overlapping_measuring_thread() {
    let _subscriber = trace_test();
    let barrier = tracing::info_span!("arrange").in_scope(|| Barrier::new(2));
    let (empty, worker) = tracing::info_span!("act").in_scope(|| {
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| overlapping_round_trip::<257>(&barrier));
            barrier.wait();
            let empty = measure(|| {
                barrier.wait();
                barrier.wait();
                37
            });
            (empty, worker.join().expect("measuring worker"))
        })
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(empty, (37, AllocationDelta::default()));
        assert_eq!(worker, (257 * 0x53, expected_delta::<257>()));
    });
}

#[test]
fn nested_window_preserves_outer_traffic_before_and_after_it() {
    let _subscriber = trace_test();
    let sizes = tracing::info_span!("arrange").in_scope(|| [17, 31, 63]);
    let ((before, inner, after), outer) = tracing::info_span!("act").in_scope(|| {
        measure(|| {
            let before = round_trip::<17>();
            let inner = measure(round_trip::<31>);
            let after = round_trip::<63>();
            (before, inner, after)
        })
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(before, sizes[0] * 0x53);
        assert_eq!(inner, (sizes[1] * 0x53, expected_delta::<31>()));
        assert_eq!(after, sizes[2] * 0x53);
        assert_eq!(
            outer,
            AllocationDelta {
                allocations: sizes.len(),
                deallocations: sizes.len(),
                reallocations: 0,
                bytes_allocated: sizes.iter().sum(),
                bytes_deallocated: sizes.iter().sum(),
            }
        );
        assert_eq!(outer.bytes_retained(), 0);
    });
}

#[test]
fn panicking_inner_window_preserves_outer_and_subsequent_measurements() {
    let _subscriber = trace_test();
    // Allocate the panic payload before measuring. resume_unwind avoids the
    // process-wide panic hook, which could allocate or be changed by peer tests.
    let payload = tracing::info_span!("arrange").in_scope(|| Box::new(37_usize));
    let ((before, panic, after), outer) = tracing::info_span!("act").in_scope(|| {
        measure(|| {
            let before = measure(round_trip::<17>);
            let panic = catch_unwind(|| {
                measure(|| {
                    let buffer = black_box(Box::new([0x53_u8; 31]));
                    black_box(&buffer);
                    resume_unwind(payload);
                })
            })
            .expect_err("inner measurement must propagate the panic");
            let after = measure(round_trip::<63>);
            (before, panic, after)
        })
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(before, (17 * 0x53, expected_delta::<17>()));
        assert_eq!(after, (63 * 0x53, expected_delta::<63>()));
        assert_eq!(
            *panic.downcast::<usize>().expect("original panic payload"),
            37
        );
        // Unwinding may acquire implementation-owned exception storage. It
        // cannot remove the three known buffer events or their requested bytes.
        assert!(outer.allocations >= before.1.allocations + 1 + after.1.allocations);
        assert!(outer.deallocations >= before.1.deallocations + 1 + after.1.deallocations);
        assert!(outer.bytes_allocated >= 17 + 31 + 63);
        assert!(outer.bytes_deallocated >= 17 + 31 + 63);
        assert_eq!(outer.bytes_retained(), 0);
        assert_eq!(
            measure(round_trip::<127>),
            (127 * 0x53, expected_delta::<127>())
        );
    });
}

#[test]
fn panicking_outer_window_leaves_later_windows_usable() {
    let _subscriber = trace_test();
    let payload = tracing::info_span!("arrange").in_scope(|| Box::new(71_usize));
    let panic = tracing::info_span!("act").in_scope(|| {
        catch_unwind(|| {
            measure(|| {
                let buffer = black_box(Box::new([0x53_u8; 31]));
                black_box(&buffer);
                resume_unwind(payload);
            })
        })
        .expect_err("outer measurement must propagate the panic")
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(
            *panic.downcast::<usize>().expect("original panic payload"),
            71
        );
        assert_eq!(round_trip::<17>(), 17 * 0x53);
        assert_eq!(measure(|| 37), (37, AllocationDelta::default()));
        assert_eq!(
            measure(round_trip::<257>),
            (257 * 0x53, expected_delta::<257>())
        );
    });
}
