use super::super::block::Block;
use mnemosyne_core::constants::SEGMENT_ALIGN;
use moirai_parallel::{for_each_chunk_mut_with, Adaptive};
use std::mem::MaybeUninit;
use std::ptr::NonNull;

#[cfg(test)]
use super::CACHE_LINE_SIZE;
use super::{ArenaLayoutNumaPolicy, NUMA_ALIGNMENT};
use crate::error::{KwaversError, KwaversResult, SystemError};
use mnemosyne_heap::numa::bind_to_node;

/// NUMA-aware memory allocation with support for multiple policies.
///
/// # Policies
///
/// - **FirstTouch**: Memory is not pre-bound to any NUMA node. On first write,
///   the OS allocates pages on the accessing thread's node. This is the default
///   and most portable strategy.
/// - **BindToNode(n)**: Memory is explicitly bound to NUMA node `n` using
///   `mbind(2)` on Linux. On non-Linux platforms, this behaves as FirstTouch.
/// - **Interleaved**: (Deferred) Memory would be interleaved across multiple
///   nodes; currently treated as FirstTouch.
///
/// # Platform Support
///
/// - **Linux**: `BindToNode` uses `mbind(2)` for explicit binding.
///   `Interleaved` requires allocator-level interleaver (planned).
/// - **Non-Linux**: All policies fall back to FirstTouch behavior.
#[derive(Debug)]
pub struct NumaAwareAllocator {
    /// Target NUMA node(s) for allocation
    policy: ArenaLayoutNumaPolicy,
    /// All tracked allocations for deallocation
    allocations: Vec<Block>,
}

impl NumaAwareAllocator {
    /// Create allocator with specified NUMA policy
    #[must_use]
    pub fn with_policy(policy: ArenaLayoutNumaPolicy) -> Self {
        Self {
            policy,
            allocations: Vec::new(),
        }
    }

    /// Allocate memory with NUMA awareness
    ///
    /// # Mathematical Specification
    ///
    /// **Precondition**: $\text{size} > 0 \land \text{align}$ is power of 2
    /// **Postcondition**: Returned pointer is $\text{align}$-byte aligned
    ///                    with best-effort NUMA policy
    ///
    /// # Placement Guarantees
    ///
    /// - **FirstTouch**: Pages are allocated unbound; OS places them on first access
    /// - **BindToNode(n)**: Pages are bound to NUMA node `n` via `mbind(2)` (Linux only)
    /// - **Interleaved**: Currently treated as FirstTouch; deferred for future work
    ///
    /// # Errors
    /// - Returns [`KwaversError::System`] if `size` or `align` violate an
    ///   allocation-layout precondition.
    pub fn allocate(&mut self, size: usize, align: usize) -> KwaversResult<NonNull<u8>> {
        // Validate the caller's alignment request up front so an invalid `align`
        // surfaces with a descriptive error rather than the generic null-pointer
        // fallback from mnemosyne. mnemosyne always returns `SEGMENT_ALIGN`-
        // aligned memory (`SEGMENT_ALIGN >= NUMA_ALIGNMENT`), so the request is
        // satisfied whenever `align <= SEGMENT_ALIGN`.
        if !align.is_power_of_two() || align > SEGMENT_ALIGN {
            return Err(KwaversError::System(SystemError::MemoryAllocation {
                requested_bytes: size,
                reason: "Invalid align for NUMA allocation".to_owned(),
            }));
        }
        // `NUMA_ALIGNMENT` is the historical floor this allocator enforced; keep
        // the bound in the contract even though mnemosyne over-satisfies it.
        debug_assert!(align.max(NUMA_ALIGNMENT) <= SEGMENT_ALIGN);

        let block = Block::new(size, SEGMENT_ALIGN)?;
        let ptr = block.ptr();

        // Apply NUMA policy to the allocated region.
        match self.policy {
            ArenaLayoutNumaPolicy::None => {
                // No NUMA policy applied; memory uses default OS allocation.
            }
            ArenaLayoutNumaPolicy::FirstTouch => {
                // No explicit binding; OS handles on first access.
            }
            ArenaLayoutNumaPolicy::BindToNode(node) => {
                // Explicitly bind to the requested node (Linux only; no-op elsewhere).
                // SAFETY: ptr is valid for size bytes.
                let bind_result = unsafe { bind_to_node(ptr.as_ptr(), size, node) };
                if let Err(e) = bind_result {
                    // Log the error but don't fail allocation; fall back to FirstTouch.
                    log::warn!(
                        "failed to bind NUMA allocation to node {}; falling back to FirstTouch placement: {:?}",
                        node.get(),
                        e
                    );
                }
            }
            ArenaLayoutNumaPolicy::Interleaved => {
                // Deferred: would require allocator-level interleaver.
                // Currently falls back to FirstTouch.
            }
        }

        // Track this allocation for safe deallocation.
        self.allocations.push(block);

        Ok(ptr)
    }

    /// Reset initialized values under the first-touch policy. A write
    /// cannot migrate pages that the OS already placed. For fresh storage
    /// use [`Self::allocate_initialized`].
    ///
    /// ```compile_fail
    /// use kwavers_core::arena::NumaAwareAllocator;
    /// let p = std::ptr::NonNull::<u8>::dangling();
    /// NumaAwareAllocator::default().first_touch_parallel(p, 1);
    /// ```
    pub fn first_touch_parallel<T: Send + Copy + Default>(&self, values: &mut [T]) {
        if matches!(self.policy, ArenaLayoutNumaPolicy::FirstTouch) {
            initialize(values, |chunk| chunk.fill(T::default()));
        }
    }

    /// Allocate fresh storage and write valid defaults before exposing any T.
    /// Other policies initialize serially after the placement request.
    ///
    /// # Errors
    /// Rejects empty, zero-sized, overflowing or unsupported layouts and
    /// propagates allocation failure.
    pub fn allocate_initialized<T: Send + Copy + Default>(
        &mut self,
        len: usize,
    ) -> KwaversResult<&mut [T]> {
        let layout = std::alloc::Layout::array::<T>(len).map_err(|_| {
            KwaversError::System(SystemError::MemoryAllocation {
                requested_bytes: usize::MAX,
                reason: "Invalid typed NUMA layout".to_owned(),
            })
        })?;
        let ptr = self
            .allocate(layout.size(), layout.align())?
            .cast::<MaybeUninit<T>>();
        // SAFETY: a new nonempty allocation of exactly this array layout.
        // The allocator owns it for the returned loan. No T is assumed valid.
        let buf = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), len) };
        let write = |chunk: &mut [MaybeUninit<T>]| chunk.fill(MaybeUninit::new(T::default()));
        if matches!(self.policy, ArenaLayoutNumaPolicy::FirstTouch) {
            initialize(buf, write);
        } else {
            write(buf);
        }
        // SAFETY: each element was written above. A panic cannot reach here.
        Ok(unsafe { buf.assume_init_mut() })
    }

    /// Get current NUMA policy
    #[inline]
    #[must_use]
    pub fn policy(&self) -> ArenaLayoutNumaPolicy {
        self.policy
    }
}

fn initialize<T: Send>(buf: &mut [T], fill: impl Fn(&mut [T]) + Send + Sync) {
    if buf.is_empty() {
        return;
    }
    if std::mem::size_of_val(buf) <= NUMA_ALIGNMENT {
        fill(buf);
        return;
    }
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk = buf.len().div_ceil(workers);
    for_each_chunk_mut_with::<Adaptive, _, _>(buf, chunk, fill);
}

impl Default for NumaAwareAllocator {
    fn default() -> Self {
        Self {
            policy: ArenaLayoutNumaPolicy::FirstTouch,
            allocations: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_numa_allocator() {
        let mut alloc = NumaAwareAllocator::with_policy(ArenaLayoutNumaPolicy::FirstTouch);

        assert!(alloc.allocate(0, CACHE_LINE_SIZE).is_err());
        assert!(alloc.allocate(1, 3).is_err());
        assert!(alloc.allocate_initialized::<()>(32).is_err());
        assert!(alloc.allocate_initialized::<f64>(usize::MAX).is_err());
        let mut values = [1u8; 128];
        alloc.first_touch_parallel(&mut values);
        assert_eq!(values, [0; 128]);
    }
}
