// Temporary arenas — bump allocator and scoped slab arena.
//
// * [`BumpAllocator`]: O(1) sequential allocator; reset to reuse entire pool.
// * [`ScopedArena`]: `FieldArena` wrapper with scope-based cleanup.
//
// # References
// - Evans J. (2006). BSDCan Conference, 157–168 (jemalloc arena design).

use super::block::Block;
use mnemosyne_core::{constants::SEGMENT_ALIGN, Align};
use std::cell::Cell;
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
/// Storage and alignment checks use Mnemosyne. No allocation is made
/// on the successful suballocation or reset path.
#[allow(missing_debug_implementations)]
pub struct BumpAllocator {
    memory: Block,
    offset: Cell<usize>,
}

impl BumpAllocator {
    /// Reserve one segment-aligned slab.
    ///
    /// # Errors
    /// Rejects empty or invalid layouts and reports allocation failure.
    pub fn new(size_bytes: usize) -> KwaversResult<Self> {
        Ok(Self {
            memory: Block::new(size_bytes, SEGMENT_ALIGN)?,
            offset: Cell::new(0),
        })
    }

    /// Allocate a nonempty block aligned to a power of two up to the segment alignment.
    ///
    /// # Errors
    /// Returns an allocation error for an invalid request or insufficient space.
    pub fn allocate(&self, size: usize, align: usize) -> KwaversResult<NonNull<u8>> {
        let offset = self.offset.get();
        let invalid = || {
            KwaversError::System(crate::error::SystemError::MemoryAllocation {
                requested_bytes: size,
                reason: format!(
                    "Invalid or exhausted bump allocation (alignment {align}, {} bytes available)",
                    self.memory.len() - offset
                ),
            })
        };
        if size == 0 || align > SEGMENT_ALIGN {
            return Err(invalid());
        }
        let start = Align::new(align)
            .and_then(|a| a.align_up(offset))
            .ok_or_else(invalid)?;
        let end = start
            .checked_add(size)
            .filter(|&n| n <= self.memory.len())
            .ok_or_else(invalid)?;
        self.offset.set(end);
        // SAFETY: start < end <= capacity. The base satisfies every supported alignment.
        Ok(unsafe { self.memory.ptr().add(start) })
    }

    /// Reset the allocator — all previous allocations are invalidated.
    pub fn reset(&self) {
        self.offset.set(0);
    }

    /// Bytes consumed since last [`reset`][Self::reset].
    pub fn used_bytes(&self) -> usize {
        self.offset.get()
    }

    /// Total capacity in bytes.
    pub fn total_bytes(&self) -> usize {
        self.memory.len()
    }
}

// ─── ScopedArena ──────────────────────────────────────────────────────────────

/// Fields are released together at scope exit, like [`FieldArena`].
#[allow(missing_debug_implementations)]
pub struct ScopedArena {
    arena: FieldArena,
}

impl ScopedArena {
    /// Create a scoped arena with the given configuration.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new(config: ArenaConfig) -> KwaversResult<Self> {
        Ok(Self {
            arena: FieldArena::new(config)?,
        })
    }

    /// Allocate a field; it will be freed when the arena is dropped.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn alloc_field(&mut self) -> KwaversResult<&mut [f64]> {
        self.arena.allocate_field()
    }

    /// Snapshot of current allocation statistics.
    pub fn stats(&self) -> ArenaStats {
        self.arena.stats()
    }
}
