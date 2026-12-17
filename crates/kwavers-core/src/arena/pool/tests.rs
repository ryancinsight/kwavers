#![expect(
    clippy::unwrap_used,
    reason = "test assertions: a failed unwrap is the test failure"
)]

use super::*;
use std::sync::Arc;

#[test]
fn test_pool_config_buffer_size_alignment() {
    // 100 × 8 = 800 bytes → rounds up to 832 (= 13 × 64)
    let config = PoolConfig::for_scalar_field::<f64>(100, 16, -1);
    let raw_size = 100 * 8;
    let padded = (raw_size + 63) & !63;
    assert_eq!(config.buffer_size(), padded);
    assert_eq!(config.buffer_size() % 64, 0);
}

#[test]
fn test_pool_acquire_release_cycle() {
    let config = PoolConfig::for_scalar_field::<f64>(128, 4, -1);
    let pool = BufferPool::new(config).expect("pool must create");

    assert_eq!(pool.stats().allocated, 0);

    let buf = pool.acquire().expect("first acquire must succeed");
    assert_eq!(pool.stats().allocated, 1);

    drop(buf);
    assert_eq!(pool.stats().allocated, 0);
}

#[test]
fn test_pool_exhaustion_then_recycle() {
    let config = PoolConfig::for_scalar_field::<f64>(64, 2, -1);
    let pool = BufferPool::new(config).expect("pool must create");

    let b0 = pool.acquire().expect("first acquire");
    let b1 = pool.acquire().expect("second acquire");

    assert!(pool.acquire().is_err());

    drop(b0);
    assert_eq!(pool.stats().allocated, 1);

    let _b2 = pool.acquire().expect("acquire after release must succeed");
    drop(b1);
    drop(_b2);
    assert_eq!(pool.stats().allocated, 0);
}

#[test]
fn test_buffer_batch_all_or_nothing() {
    let config = PoolConfig::for_scalar_field::<f64>(64, 3, -1);
    let pool = BufferPool::new(config).expect("pool must create");

    assert!(BufferBatch::acquire(&pool, 4).is_err());
    assert_eq!(pool.stats().allocated, 0);
}

#[test]
fn test_pool_stats_peak_tracking() {
    let config = PoolConfig::for_scalar_field::<f64>(64, 4, -1);
    let pool = BufferPool::new(config).expect("pool must create");

    let b0 = pool.acquire().unwrap();
    let b1 = pool.acquire().unwrap();
    let b2 = pool.acquire().unwrap();

    assert_eq!(pool.stats().peak_allocated, 3);

    drop(b0);
    drop(b1);
    drop(b2);

    assert_eq!(pool.stats().peak_allocated, 3);
    assert_eq!(pool.stats().allocated, 0);
}

#[test]
fn test_pooled_buffer_typed_access() {
    let config = PoolConfig::for_scalar_field::<f64>(8, 2, -1);
    let pool = BufferPool::new(config).expect("pool must create");
    let mut buf = pool.acquire().expect("acquire");

    let data: &mut [f64] = buf.as_typed_mut();
    assert_eq!(data.len(), 8);
    data[0] = std::f64::consts::PI;
    assert_eq!(buf.as_typed::<f64>()[0], std::f64::consts::PI);
}

/// A freshly acquired buffer is fully initialised (zeroed by `new`).
///
/// Before kwavers#1798 the free list lived inside the buffers, so the first
/// word of every acquired buffer held the stale free-list pointer and the rest
/// was uninitialised memory from the allocator.
#[test]
fn acquired_buffer_is_zero_initialised() {
    let config = PoolConfig::for_scalar_field::<f64>(16, 3, -1);
    let pool = BufferPool::new(config).expect("pool must create");
    let held: Vec<_> = (0..3).map(|_| pool.acquire().expect("acquire")).collect();
    for buffer in &held {
        assert!(
            buffer.as_bytes().iter().all(|&byte| byte == 0),
            "acquired buffer must not expose free-list links or uninitialised bytes"
        );
    }
}

/// Concurrent acquire/release never hands one buffer to two owners.
///
/// Each owner stamps its whole buffer with a unique tag, yields, and checks
/// the tag survived. A Treiber-stack ABA (kwavers#1798; Treiber 1986,
/// Michael & Scott 1996 §2 on the ABA problem) installs an owned buffer as
/// the free-list head, so a later acquire aliases it and the check fails.
#[test]
fn concurrent_acquire_release_never_aliases_buffers() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let config = PoolConfig::for_scalar_field::<u64>(64, 3, -1);
    let pool = BufferPool::new(config).expect("pool must create");
    let next_tag = Arc::new(AtomicU64::new(1));
    let workers: Vec<_> = (0..4)
        .map(|_| {
            let pool = Arc::clone(&pool);
            let next_tag = Arc::clone(&next_tag);
            std::thread::spawn(move || {
                for _ in 0..2_000 {
                    let Ok(mut buffer) = pool.acquire() else {
                        std::thread::yield_now();
                        continue;
                    };
                    let tag = next_tag.fetch_add(1, Ordering::Relaxed);
                    buffer.as_typed_mut::<u64>().fill(tag);
                    std::thread::yield_now();
                    assert!(
                        buffer.as_typed::<u64>().iter().all(|&word| word == tag),
                        "buffer was handed to a second owner"
                    );
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().expect("worker must not panic");
    }
    assert_eq!(pool.stats().allocated, 0);
}

/// A configuration whose size overflows `usize` is rejected, not wrapped.
#[test]
fn overflowing_pool_size_is_rejected() {
    let config = PoolConfig {
        elements: usize::MAX / 2,
        element_size: 8,
        capacity: 2,
        numa_node: -1,
    };
    assert!(BufferPool::new(config).is_err());
}
