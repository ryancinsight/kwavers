// Temporary arenas — bump allocator and scoped slab arena.
//
// * [`BumpAllocator`]: O(1) sequential allocator; reset to reuse entire pool.
// * [`ScopedArena`]: `FieldArena` wrapper that tracks live slots for ordered
//   cleanup (useful when RAII field references cannot be returned to callers).
//
// # References
// - Evans J. (2006). BSDCan Conference, 157–168 (jemalloc arena design).

use mnemosyne::Mnemosyne;
use mnemosyne_core::constants::SEGMENT_ALIGN;
use std::alloc::{GlobalAlloc, Layout};
use std::cell::RefCell;
use std::ptr::NonNull;

use crate::error::{KwaversError, KwaversResult};

use super::field_arena::{ArenaConfig, ArenaStats, FieldArena};

// ─── BumpAllocator ────────────────────────────────────────────────────────────

/// High-performance bump (linear) allocator for sequential allocations.
///
/// Allocation is O(1): an integer offset is bumped forward.
/// Individual deallocation is unsupported; call [`reset`][Self::reset] to
/// reclaim the entire pool at once.
///
/// # Algorithm
///
/// **Theorem** (Alignment): For any alignment `a = 2^k` and offset `off`,
/// the aligned offset `aligned = (off + a - 1) & !(a - 1)` satisfies
/// `aligned ≡ 0 (mod a)` and `aligned ≥ off`.
///
/// **Proof**: Let `off = q·a + r` with `0 ≤ r < a`.
/// - If `r = 0`: `aligned = q·a` = off. ✓
/// - If `r > 0`: `aligned = (q+1)·a`. Since `a = 2^k`, `(q+1)·a ≡ 0 (mod a)`. ✓
/// - In both cases `aligned ≥ off`. ∎
#[allow(missing_debug_implementations)]
pub struct BumpAllocator {
    memory: NonNull<u8>,
    offset: RefCell<usize>,
    layout: Layout,
}

impl BumpAllocator {
    /// Create a bump allocator with `size_bytes` capacity (64-byte aligned).
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new(size_bytes: usize) -> KwaversResult<Self> {
        let invalid = || {
            KwaversError::System(crate::error::SystemError::MemoryAllocation {
                requested_bytes: size_bytes,
                reason: "Invalid bump allocator capacity or allocation failed".to_owned(),
            })
        };
        let layout = Layout::from_size_align(size_bytes, SEGMENT_ALIGN).map_err(|_| invalid())?;
        if size_bytes == 0 {
            return Err(invalid());
        }
        // SAFETY: layout has nonzero size and valid alignment. Keep it
        // with the returned block for the matching provider release.
        let memory = NonNull::new(unsafe { Mnemosyne.alloc(layout) }).ok_or_else(invalid)?;
        Ok(Self {
            memory,
            offset: RefCell::new(0),
            layout,
        })
    }

    /// Allocate a nonempty block aligned to a power of two up to the segment alignment.
    ///
    /// # Errors
    /// Returns an allocation error for an invalid request or insufficient space.
    pub fn allocate(&self, size: usize, align: usize) -> KwaversResult<NonNull<u8>> {
        let mut offset = self.offset.borrow_mut();
        let invalid = || {
            KwaversError::System(crate::error::SystemError::MemoryAllocation {
                requested_bytes: size,
                reason: format!(
                    "Invalid or exhausted bump allocation (alignment {align}, {} bytes available)",
                    self.layout.size() - *offset
                ),
            })
        };
        if size == 0 || !align.is_power_of_two() || align > self.layout.align() {
            return Err(invalid());
        }
        let mask = align - 1;
        let start = offset.checked_add(mask).ok_or_else(invalid)? & !mask;
        let end = start
            .checked_add(size)
            .filter(|&n| n <= self.layout.size())
            .ok_or_else(invalid)?;
        *offset = end;
        // SAFETY: start < end <= layout.size(). The base satisfies align.
        Ok(unsafe { self.memory.add(start) })
    }

    /// Reset the allocator — all previous allocations are invalidated.
    pub fn reset(&self) {
        *self.offset.borrow_mut() = 0;
    }

    /// Bytes consumed since last [`reset`][Self::reset].
    pub fn used_bytes(&self) -> usize {
        *self.offset.borrow()
    }

    /// Total capacity in bytes.
    pub fn total_bytes(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for BumpAllocator {
    fn drop(&mut self) {
        // SAFETY: this allocator owns the live block returned by
        // Mnemosyne.alloc with exactly this layout, and releases it once.
        unsafe { Mnemosyne.dealloc(self.memory.as_ptr(), self.layout) }
    }
}

// ─── ScopedArena ──────────────────────────────────────────────────────────────

/// A [`FieldArena`] wrapper that tracks allocated slot indices for ordered cleanup.
///
/// Useful when the caller cannot hold RAII guards returned by
/// [`FieldArena::allocate_field`] (e.g. in iterator adaptors).
#[allow(missing_debug_implementations)]
pub struct ScopedArena {
    arena: FieldArena,
    /// Ordered list of allocated field indices (for cleanup bookkeeping).
    allocated_stack: RefCell<Vec<usize>>,
}

impl ScopedArena {
    /// Create a scoped arena with the given configuration.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new(config: ArenaConfig) -> KwaversResult<Self> {
        Ok(Self {
            arena: FieldArena::new(config)?,
            allocated_stack: RefCell::new(Vec::new()),
        })
    }

    /// Allocate a field; it will be freed when the arena is dropped.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn alloc_field(&mut self) -> KwaversResult<&mut [f64]> {
        let field = self.arena.allocate_field()?;
        // Record slot index count for deallocation bookkeeping.
        let count = self.allocated_stack.borrow().len();
        self.allocated_stack.borrow_mut().push(count);
        Ok(field)
    }

    /// Snapshot of current allocation statistics.
    pub fn stats(&self) -> ArenaStats {
        self.arena.stats()
    }
}
