//! Run in a separate integration-test process because the hooks are global.
use kwavers_core::arena::BumpAllocator;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
const SIZE: usize = (8 << 20) + 721;
static ACQUIRED: AtomicUsize = AtomicUsize::new(0);
static RELEASED: AtomicUsize = AtomicUsize::new(0);
static COUNT: AtomicUsize = AtomicUsize::new(0);
static FREES: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn acquire(p: *mut c_void, size: usize) {
    if size == SIZE {
        ACQUIRED.store(p as usize, SeqCst);
        COUNT.fetch_add(1, SeqCst);
    }
}
unsafe extern "C" fn release(p: *mut c_void, size: usize) {
    if p as usize == ACQUIRED.load(SeqCst) && size >= SIZE {
        RELEASED.store(p as usize, SeqCst);
        FREES.fetch_add(1, SeqCst);
    }
}

struct Hooks;
impl Drop for Hooks {
    fn drop(&mut self) {
        mnemosyne::register_alloc_hook(None);
        mnemosyne::register_free_hook(None);
    }
}

#[test]
fn one_provider_observes_exactly_one_slab_across_resets() -> Result<(), Box<dyn std::error::Error>>
{
    let _hooks = Hooks;
    mnemosyne::register_alloc_hook(Some(acquire));
    mnemosyne::register_free_hook(Some(release));
    let arena = BumpAllocator::new(SIZE)?;
    let base = arena.allocate(1, 64)?;
    for _ in 0..8 {
        arena.reset();
        assert_eq!(arena.allocate(5, 64)?, base);
        assert_eq!((arena.allocate(19, 4096)?.as_ptr() as usize) % 4096, 0);
    }
    assert_eq!(FREES.load(SeqCst), 0);
    drop(arena);
    assert_eq!((COUNT.load(SeqCst), FREES.load(SeqCst)), (1, 1));
    assert_eq!(ACQUIRED.load(SeqCst), base.as_ptr() as usize);
    assert_eq!(RELEASED.load(SeqCst), base.as_ptr() as usize);
    Ok(())
}

#[test]
fn invalid_requests_preserve_cursor() -> Result<(), Box<dyn std::error::Error>> {
    assert!(BumpAllocator::new(0).is_err());
    assert!(BumpAllocator::new(usize::MAX).is_err());
    let arena = BumpAllocator::new(4096)?;
    let first = arena.allocate(5, 1)?;
    for (size, alignment) in [(1, 0), (1, 3), (0, 4), (usize::MAX, 8), (4096, 64)] {
        assert!(arena.allocate(size, alignment).is_err());
        assert_eq!(arena.used_bytes(), 5);
    }
    assert_eq!(
        arena.allocate(4096 - 64, 64)?.as_ptr() as usize,
        first.as_ptr() as usize + 64
    );
    assert_eq!(arena.used_bytes(), 4096);
    assert!(arena.allocate(1, 1).is_err());
    Ok(())
}
