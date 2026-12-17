use super::{allocate_numa_aware, PoolConfig, PoolStats};
use crate::error::{KwaversError, KwaversResult};
use eunomia::layout::{cast_slice, cast_slice_mut, Pod};
use mnemosyne_arena::deallocate_large_or_huge;
use mnemosyne_backend::MemoryBackendWrapper;
use mnemosyne_core::types::Segment;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Free-list state guarded by the pool mutex.
#[derive(Debug)]
struct FreeList {
    /// Indices of buffers not currently owned by a [`PooledBuffer`].
    free: Vec<usize>,
    /// Largest number of buffers owned at once.
    peak_allocated: usize,
}

/// NUMA-aware pool of fixed-size, 64-byte-aligned buffers.
///
/// Buffers are tracked by index in a mutex-guarded free list kept outside
/// the buffers, so no pool metadata ever aliases buffer contents and an
/// index is owned by at most one [`PooledBuffer`] at a time. The whole
/// block is zeroed once at construction, so every byte a buffer exposes is
/// initialised; a recycled buffer keeps the contents its last owner wrote.
#[derive(Debug)]
pub struct BufferPool {
    config: PoolConfig,
    buffer_size: usize,
    memory: NonNull<u8>,
    free_list: Mutex<FreeList>,
    segment_ptr: *mut Segment,
}

// SAFETY: `memory` and `segment_ptr` are owned by the pool and released only
// in `Drop`. Shared access through `&BufferPool` mutates nothing but the
// `Mutex`-guarded free list; buffer bytes are reached only through a
// `PooledBuffer`, whose index the free list hands to exactly one owner.
unsafe impl Send for BufferPool {}
// SAFETY: see `Send`; concurrent `acquire`/`release` serialise on the mutex.
unsafe impl Sync for BufferPool {}

impl BufferPool {
    /// Create a new buffer pool.
    ///
    /// Allocates `config.buffer_size() × capacity` bytes, zeroes them and
    /// puts every buffer index on the free list.
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if `capacity`, `elements` or
    ///   `element_size` is zero, or if the pool size overflows `usize`.
    /// - Propagates any `KwaversError` returned by the allocator.
    ///
    pub fn new(config: PoolConfig) -> KwaversResult<Arc<Self>> {
        let invalid = |reason: &str| {
            KwaversError::Validation(crate::error::ValidationError::InvalidValue {
                parameter: "pool_config".to_owned(),
                value: 0.0,
                reason: reason.to_owned(),
            })
        };
        if config.capacity == 0 || config.elements == 0 || config.element_size == 0 {
            return Err(invalid(
                "Pool capacity, elements and element size must be non-zero",
            ));
        }
        let buffer_size = config
            .checked_buffer_size()
            .ok_or_else(|| invalid("Pool buffer size overflows usize"))?;
        let total_size = buffer_size
            .checked_mul(config.capacity)
            .ok_or_else(|| invalid("Pool total size overflows usize"))?;

        let (memory, segment_ptr) = allocate_numa_aware(total_size)?;
        // SAFETY: `memory` is a fresh allocation valid for `total_size` bytes
        // and nothing references it yet.
        unsafe { std::ptr::write_bytes(memory.as_ptr(), 0, total_size) };

        Ok(Arc::new(Self {
            free_list: Mutex::new(FreeList {
                // Reverse order so the first acquire returns buffer 0.
                free: (0..config.capacity).rev().collect(),
                peak_allocated: 0,
            }),
            config,
            buffer_size,
            memory,
            segment_ptr,
        }))
    }

    /// Lock the free list. Nothing that can panic runs while it is held, and
    /// `free` never reallocates (its capacity is the pool capacity), so a
    /// poisoned lock still guards a consistent list.
    fn lock(&self) -> MutexGuard<'_, FreeList> {
        self.free_list
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Acquire a buffer from the pool.
    /// # Errors
    /// - Returns `KwaversError::System` if every buffer is in use.
    ///
    pub fn acquire(self: &Arc<Self>) -> KwaversResult<PooledBuffer> {
        let mut list = self.lock();
        let index = list.free.pop().ok_or_else(|| {
            KwaversError::System(crate::error::SystemError::ResourceUnavailable {
                resource: "buffer pool".to_owned(),
            })
        })?;
        let allocated = self.config.capacity - list.free.len();
        list.peak_allocated = list.peak_allocated.max(allocated);
        drop(list);
        Ok(PooledBuffer {
            index,
            pool: Arc::clone(self),
        })
    }

    /// Return buffer `index` to the free list.
    fn release(&self, index: usize) {
        self.lock().free.push(index);
    }

    /// Get current pool statistics.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        let list = self.lock();
        PoolStats {
            capacity: self.config.capacity,
            allocated: self.config.capacity - list.free.len(),
            peak_allocated: list.peak_allocated,
            buffer_size: self.buffer_size,
            total_memory: self.buffer_size * self.config.capacity,
        }
    }

    /// Get buffer size in bytes.
    #[must_use]
    pub fn buffer_size(&self) -> usize {
        self.buffer_size
    }

    /// Get reference to pool configuration.
    #[must_use]
    pub fn config(&self) -> &PoolConfig {
        &self.config
    }
}

impl Drop for BufferPool {
    fn drop(&mut self) {
        // SAFETY: `memory` and `segment_ptr` come from `allocate_large_or_huge`
        // in `new`; every `PooledBuffer` holds an `Arc` to the pool, so no
        // buffer outlives this deallocation.
        let _released = unsafe {
            deallocate_large_or_huge::<MemoryBackendWrapper>(self.memory.as_ptr(), self.segment_ptr)
        };
    }
}

/// RAII guard for a buffer acquired from [`BufferPool`].
///
/// Automatically returns the buffer to the pool when dropped.
#[derive(Debug)]
pub struct PooledBuffer {
    index: usize,
    pool: Arc<BufferPool>,
}

impl PooledBuffer {
    fn start(&self) -> *mut u8 {
        // SAFETY: `index < capacity`, so the offset stays inside the
        // `buffer_size × capacity` allocation.
        unsafe {
            self.pool
                .memory
                .as_ptr()
                .add(self.index * self.pool.buffer_size)
        }
    }

    /// View buffer as an immutable byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: the range lies in the pool allocation, was zeroed in `new`
        // (so it is initialised), and this guard is its only owner; the
        // shared borrow of `self` excludes `as_bytes_mut` for its lifetime.
        unsafe { std::slice::from_raw_parts(self.start(), self.pool.buffer_size) }
    }

    /// View buffer as a mutable byte slice.
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `as_bytes`; the exclusive borrow of `self` and unique
        // index ownership rule out any other reference to these bytes.
        unsafe { std::slice::from_raw_parts_mut(self.start(), self.pool.buffer_size) }
    }

    /// View buffer as an immutable typed slice.
    ///
    /// `T` must be plain old data (any bit pattern valid), so the view never
    /// materialises an invalid value.
    /// # Panics
    /// - Panics if the buffer size is not a multiple of `size_of::<T>()` or
    ///   `T` needs more than 64-byte alignment.
    ///
    #[must_use]
    pub fn as_typed<T: Pod>(&self) -> &[T] {
        cast_slice(self.as_bytes())
    }

    /// View buffer as a mutable typed slice.
    /// # Panics
    /// - Panics if the buffer size is not a multiple of `size_of::<T>()` or
    ///   `T` needs more than 64-byte alignment.
    ///
    #[must_use]
    pub fn as_typed_mut<T: Pod>(&mut self) -> &mut [T] {
        cast_slice_mut(self.as_bytes_mut())
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        self.pool.release(self.index);
    }
}
