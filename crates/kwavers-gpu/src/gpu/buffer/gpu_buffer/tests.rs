use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
use std::thread;
use std::time::Duration;

use super::readback::ReadbackLock;
use crate::gpu::MappedBufferGuard;

fn noop_waker() -> Waker {
    fn clone(_: *const ()) -> RawWaker {
        RawWaker::new(std::ptr::null(), &VTABLE)
    }
    fn wake(_: *const ()) {}
    fn wake_by_ref(_: *const ()) {}
    fn drop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, wake, wake_by_ref, drop);
    // SAFETY: The vtable functions are pure no-ops that never dereference the pointer.
    unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
}

fn poll_once<F: Future>(fut: Pin<&mut F>) -> Poll<F::Output> {
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    fut.poll(&mut cx)
}

#[test]
fn mapped_buffer_guard_runs_on_normal_drop() {
    let unmapped = AtomicBool::new(false);
    {
        let _guard = MappedBufferGuard::new(|| {
            unmapped.store(true, Ordering::SeqCst);
        });
        assert!(!unmapped.load(Ordering::SeqCst));
    }
    assert!(unmapped.load(Ordering::SeqCst));
}

#[test]
fn mapped_buffer_guard_runs_on_early_error_return() {
    let unmapped = AtomicBool::new(false);
    let result: Result<(), &'static str> = (|| {
        let _guard = MappedBufferGuard::new(|| {
            unmapped.store(true, Ordering::SeqCst);
        });
        Err("simulated get_mapped_range failure")?;
        Ok(())
    })();
    assert!(result.is_err());
    assert!(unmapped.load(Ordering::SeqCst));
}

#[test]
fn mapped_buffer_guard_runs_on_panic_unwind() {
    let unmapped = AtomicBool::new(false);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _guard = MappedBufferGuard::new(|| {
            unmapped.store(true, Ordering::SeqCst);
        });
        panic!("simulated unwind while mapped");
    }));
    assert!(panicked.is_err());
    assert!(unmapped.load(Ordering::SeqCst));
}

#[test]
fn readback_lock_serializes_concurrent_threads() {
    let lock = Arc::new(ReadbackLock::default());
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let lock = Arc::clone(&lock);
            let active = Arc::clone(&active);
            let max_active = Arc::clone(&max_active);
            let completed = Arc::clone(&completed);
            thread::spawn(move || {
                for _ in 0..5 {
                    pollster::block_on(async {
                        let _permit = lock.acquire().await;
                        let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                        max_active.fetch_max(current, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(2));
                        active.fetch_sub(1, Ordering::SeqCst);
                        completed.fetch_add(1, Ordering::SeqCst);
                    });
                }
            })
        })
        .collect();

    for handle in handles {
        handle.join().unwrap();
    }

    assert_eq!(max_active.load(Ordering::SeqCst), 1);
    assert_eq!(completed.load(Ordering::SeqCst), 20);
}

#[test]
fn readback_lock_releases_on_panic_unwind() {
    let lock = ReadbackLock::default();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        pollster::block_on(async {
            let _permit = lock.acquire().await;
            panic!("simulated panic during readback");
        });
    }));
    assert!(panicked.is_err());

    pollster::block_on(async {
        let _permit = lock.acquire().await;
    });
}

#[test]
fn readback_lock_cancelled_waiter_does_not_stall_next_waiter() {
    let lock = ReadbackLock::default();

    let mut fut_a = Box::pin(lock.acquire());
    let permit_a = match poll_once(fut_a.as_mut()) {
        Poll::Ready(permit) => permit,
        Poll::Pending => panic!("uncontended acquire must be ready"),
    };

    let mut fut_b = Box::pin(lock.acquire());
    assert!(poll_once(fut_b.as_mut()).is_pending());

    let mut fut_c = Box::pin(lock.acquire());
    assert!(poll_once(fut_c.as_mut()).is_pending());

    // Cancel B while still queued, then release A; C must wake cleanly.
    drop(fut_b);
    drop(permit_a);

    let permit_c = match poll_once(fut_c.as_mut()) {
        Poll::Ready(permit) => permit,
        Poll::Pending => panic!("waiter C should acquire after A releases"),
    };
    drop(permit_c);
}

#[test]
fn readback_lock_granted_then_dropped_waiter_hands_off() {
    let lock = ReadbackLock::default();

    let mut fut_a = Box::pin(lock.acquire());
    let permit_a = match poll_once(fut_a.as_mut()) {
        Poll::Ready(permit) => permit,
        Poll::Pending => panic!("uncontended acquire must be ready"),
    };

    let mut fut_b = Box::pin(lock.acquire());
    assert!(poll_once(fut_b.as_mut()).is_pending());

    let mut fut_c = Box::pin(lock.acquire());
    assert!(poll_once(fut_c.as_mut()).is_pending());

    // Release A so ownership transfers to B, then drop B without polling it.
    drop(permit_a);
    drop(fut_b);

    let permit_c = match poll_once(fut_c.as_mut()) {
        Poll::Ready(permit) => permit,
        Poll::Pending => panic!("waiter C should inherit ownership from dropped B"),
    };
    drop(permit_c);
}
