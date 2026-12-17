//! NUMA-Aware Buffer Pool
//!
//! - 64-byte cache-line alignment: optimal SIMD/cache performance
//! - NUMA awareness: delegates topology to [`super::numa`]
//! - Batch allocation: atomic multi-buffer acquisition
//! - Index free list: O(1) acquire/release under a short mutex section
//!
//! # Algorithm
//!
//! Buffers are tracked by index in a `Mutex<Vec<usize>>` kept outside the
//! buffer memory. An index leaves the list in `acquire` and returns in the
//! owning guard's `Drop`, so each buffer has at most one owner and pool
//! metadata never shares bytes with buffer contents. The pool is
//! coarse-grained (whole-field buffers), so the lock cost is negligible next
//! to the per-buffer work. An in-buffer Treiber stack (Treiber 1986) was
//! replaced because, without tagged pointers, it suffers the ABA problem
//! (Michael & Scott 1996, §2) and races on the link word (kwavers#1798).
//!
//! # References
//!
//! - Treiber R.K. (1986). "Systems programming: coping with parallelism".
//! - Michael M.M. & Scott M.L. (1996). "Simple, fast, and practical
//!   non-blocking and blocking concurrent queue algorithms". *PODC '96*.
//! - Bonwick J. (1994). "The Slab Allocator". *USENIX Summer Technical Conference*.

mod batch;
mod pool_impl;
#[cfg(test)]
mod tests;

pub use batch::{BufferBatch, NumaPoolManager};
pub use pool_impl::{BufferPool, PooledBuffer};

use crate::error::{KwaversError, KwaversResult};
use mnemosyne_arena::allocate_large_or_huge;
use mnemosyne_backend::MemoryBackendWrapper;
use mnemosyne_core::constants::SEGMENT_ALIGN;
use mnemosyne_core::types::Segment;
use std::ptr::NonNull;

/// Cache line size for x86_64 architectures (64 bytes).
pub const CACHE_LINE_SIZE: usize = 64;

/// Default pool capacity (number of buffers).
pub const DEFAULT_POOL_CAPACITY: usize = 16;

/// Buffer pool configuration.
#[derive(Debug, Clone)]
pub struct PoolConfig {
    /// Number of elements per buffer.
    pub elements: usize,
    /// Element size in bytes.
    pub element_size: usize,
    /// Number of buffers in pool.
    pub capacity: usize,
    /// NUMA node affinity (-1 for any node).
    pub numa_node: i32,
}

impl PoolConfig {
    /// Configuration for scalar field buffers with NUMA awareness.
    ///
    /// `T` determines the element size: `element_size = size_of::<T>()`.
    ///
    /// **Size Calculation**: `total_size = ceil(n × size_of::<T>() / 64) × 64`
    #[must_use]
    pub fn for_scalar_field<T: Sized>(elements: usize, capacity: usize, numa_node: i32) -> Self {
        Self {
            elements,
            element_size: std::mem::size_of::<T>(),
            capacity,
            numa_node,
        }
    }

    /// Total size per buffer including alignment padding.
    ///
    /// Saturates at the largest cache-line multiple when the size overflows
    /// `usize`; [`BufferPool::new`](super::BufferPool::new) rejects such a
    /// configuration.
    #[must_use]
    pub fn buffer_size(&self) -> usize {
        self.checked_buffer_size()
            .unwrap_or(usize::MAX & !(CACHE_LINE_SIZE - 1))
    }

    /// Buffer size including alignment padding, or `None` on overflow.
    pub(super) fn checked_buffer_size(&self) -> Option<usize> {
        let raw_size = self.elements.checked_mul(self.element_size)?;
        Some(raw_size.checked_add(CACHE_LINE_SIZE - 1)? & !(CACHE_LINE_SIZE - 1))
    }

    /// Total memory required for the pool (saturating on overflow).
    #[must_use]
    pub fn total_memory_bytes(&self) -> usize {
        self.buffer_size().saturating_mul(self.capacity)
    }
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            elements: 1024,
            element_size: std::mem::size_of::<f64>(),
            capacity: DEFAULT_POOL_CAPACITY,
            numa_node: -1,
        }
    }
}

/// Pool allocation statistics.
#[derive(Debug, Clone, Copy)]
pub struct PoolStats {
    /// Total capacity.
    pub capacity: usize,
    /// Currently allocated.
    pub allocated: usize,
    /// Peak allocation count.
    pub peak_allocated: usize,
    /// Buffer size in bytes.
    pub buffer_size: usize,
    /// Total memory reserved.
    pub total_memory: usize,
}

impl PoolStats {
    /// Current utilization ratio [0.0, 1.0].
    #[must_use]
    pub fn utilization(&self) -> f64 {
        if self.capacity == 0 {
            0.0
        } else {
            self.allocated as f64 / self.capacity as f64
        }
    }
}

/// Allocate memory with 64-byte alignment.
/// # Errors
/// - Propagates any `KwaversError` returned by called functions.
///
pub(super) fn allocate_numa_aware(size: usize) -> KwaversResult<(NonNull<u8>, *mut Segment)> {
    // SAFETY: `size` is validated by mnemosyne's `is_valid_alloc_request`;
    // a null user pointer is mapped to the descriptive allocation error below.
    // mnemosyne allocates at least `SEGMENT_ALIGN` alignment (>= CACHE_LINE_SIZE).
    let user_ptr =
        unsafe { allocate_large_or_huge::<MemoryBackendWrapper>(size, SEGMENT_ALIGN, false) };
    let memory = NonNull::new(user_ptr).ok_or_else(|| {
        KwaversError::System(crate::error::SystemError::MemoryAllocation {
            requested_bytes: size,
            reason: "Failed to allocate NUMA-aware memory".to_owned(),
        })
    })?;

    // SAFETY: Valid pointer to allocated memory.
    // Segment pointer is stored in metadata slot by allocate_large_or_huge.
    let segment_ptr = unsafe { *((memory.as_ptr() as *mut *mut Segment).sub(1)) };

    Ok((memory, segment_ptr))
}
