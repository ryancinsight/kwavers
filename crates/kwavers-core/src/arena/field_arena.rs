// Field Arena — pre-allocated pool for simulation field arrays.
//
// Provides [`FieldArena`]: a fixed-capacity slab allocator that carves
// mutable `[f64]` slices out of a single contiguous 64-byte-aligned block.
// Direct slots advance monotonically. Only thread-local guards recycle slots.

use super::{block::Block, CACHE_LINE_SIZE};
use crate::error::{KwaversError, KwaversResult, SystemError, ValidationError};
use std::mem::size_of;

// ─── Configuration ────────────────────────────────────────────────────────────

/// Configuration for arena allocator.
///
/// Shared by [`FieldArena`], [`super::simulation_arena::ThreadLocalArena`], and
/// [`super::temp_arena::ScopedArena`].
#[derive(Debug, Clone)]
pub struct ArenaConfig {
    /// Maximum number of fields that can be allocated simultaneously.
    pub max_fields: usize,
    /// Number of elements per field.
    pub field_size: usize,
    /// Size of each element in bytes.
    pub element_size: usize,
    /// Whether to use thread-local arenas for concurrent access.
    pub thread_local: bool,
}

impl ArenaConfig {
    /// Configuration for 3-D field operations (`nx × ny × nz` elements each).
    #[must_use]
    pub fn for_3d_fields(nx: usize, ny: usize, nz: usize, max_concurrent: usize) -> Self {
        Self {
            max_fields: max_concurrent,
            field_size: nx.saturating_mul(ny).saturating_mul(nz),
            element_size: std::mem::size_of::<f64>(),
            thread_local: true,
        }
    }

    /// Configuration for 2-D field operations (`nx × ny` elements each).
    #[must_use]
    pub fn for_2d_fields(nx: usize, ny: usize, max_concurrent: usize) -> Self {
        Self {
            max_fields: max_concurrent,
            field_size: nx.saturating_mul(ny),
            element_size: std::mem::size_of::<f64>(),
            thread_local: true,
        }
    }

    /// Total memory requirement in bytes, saturating on overflow.
    #[must_use]
    pub fn total_memory_bytes(&self) -> usize {
        self.max_fields
            .saturating_mul(self.field_size)
            .saturating_mul(self.element_size)
    }
}

// ─── ArenaStats ───────────────────────────────────────────────────────────────

/// Snapshot of arena allocation statistics.
#[derive(Debug, Clone)]
pub struct ArenaStats {
    /// Maximum number of fields that can be allocated.
    pub total_fields: usize,
    /// Currently live fields.
    pub allocated_fields: usize,
    /// Size of each field in elements.
    pub field_size_elements: usize,
    /// Total memory reserved in bytes.
    pub total_memory_bytes: usize,
}

pub(super) fn exhausted() -> KwaversError {
    KwaversError::System(SystemError::ResourceUnavailable {
        resource: "arena field slot".to_owned(),
    })
}

/// Contiguous fields. Selecting a slot takes O(1), clearing it takes O(field_size).
/// Slots remain reserved until drop. For individual reuse use
/// [`super::ThreadLocalArena`].
#[derive(Debug)]
pub struct FieldArena {
    memory: Block,
    pub(super) config: ArenaConfig,
    next: usize,
}

impl FieldArena {
    /// Reserve uninitialized storage. Clear each slot before lending it so
    /// unused capacity does not require a write pass.
    ///
    /// # Errors
    /// Rejects invalid dimensions, non-f64 elements and allocation failure.
    pub fn new(config: ArenaConfig) -> KwaversResult<Self> {
        let bytes = config.total_memory_bytes();
        if config.element_size != size_of::<f64>() || bytes == 0 || bytes > isize::MAX as usize {
            return Err(KwaversError::Validation(ValidationError::InvalidValue {
                parameter: "arena_config".to_owned(),
                value: bytes as f64,
                reason: "Expected a nonempty representable slab of f64 fields".to_owned(),
            }));
        }
        let memory = Block::new(bytes, CACHE_LINE_SIZE)?;
        Ok(Self {
            memory,
            config,
            next: 0,
        })
    }

    // Return a pointer to one slot without borrowing any other slot.
    pub(super) fn slot(&self, index: usize) -> *mut [f64] {
        debug_assert!(index < self.config.max_fields);
        let len = self.config.field_size;
        let base = self.memory.ptr().cast::<f64>().as_ptr();
        std::ptr::slice_from_raw_parts_mut(base.wrapping_add(index * len), len)
    }

    /// Initialize exactly one reserved slot before forming any reference.
    ///
    /// # Safety
    /// The caller must own the exclusive reservation for this in-range index.
    pub(super) unsafe fn initialize_slot(&self, index: usize) -> *mut [f64] {
        let slot = self.slot(index);
        // SAFETY: the reserved slot has field_size aligned f64 elements.
        // Raw writes do not read recycled bytes. All-zero bits encode +0.0.
        unsafe { slot.cast::<f64>().write_bytes(0, self.config.field_size) };
        slot
    }

    /// Reserve the next initialized field.
    ///
    /// # Errors
    /// Returns an error when every slot is occupied.
    pub fn allocate_field(&mut self) -> KwaversResult<&mut [f64]> {
        if self.next == self.config.max_fields {
            return Err(exhausted());
        }
        // SAFETY: the cursor names the next unused slot, checked above.
        let slot = unsafe { self.initialize_slot(self.next) };
        self.next += 1;
        // SAFETY: the checked slab contains this initialized slot. The
        // exclusive borrow and monotonic cursor prevent overlapping loans.
        Ok(unsafe { &mut *slot })
    }

    /// Compatibility no-op. Direct slots remain reserved until drop.
    ///
    /// # Errors
    /// Always succeeds. Use a thread-local guard for early release.
    pub fn deallocate_field(&self, _field: &mut [f64]) -> KwaversResult<()> {
        Ok(())
    }

    /// Snapshot of current allocation statistics.
    #[must_use]
    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            total_fields: self.config.max_fields,
            allocated_fields: self.next,
            field_size_elements: self.config.field_size,
            total_memory_bytes: self.memory.len(),
        }
    }
}
