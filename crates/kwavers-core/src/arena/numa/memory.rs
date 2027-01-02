//! NUMA memory execution, delegated to mnemosyne-heap.
//!
//! mnemosyne-heap owns the kernel memory-policy calls — `bind_to_node`
//! (`mbind(MPOL_BIND)`), `allocate_interleaved` (`mbind(MPOL_INTERLEAVE)` /
//! `VirtualAllocExNuma`), and `first_touch` (volatile page touches) — the
//! provider home this module previously duplicated. This module keeps only
//! the parallel first-touch fan-out, which stays consumer-local because
//! mnemosyne sits below moirai and cannot depend on an executor.

use moirai_parallel::{for_each_chunk_mut_with, Parallel};
use std::mem::MaybeUninit;

use super::policy::PAGE_SIZE;

fn touch(bytes: &mut [MaybeUninit<u8>]) {
    // SAFETY: the entire exclusive chunk is writable. Mnemosyne only
    // writes one byte per 4 KiB stride and never reads the input.
    unsafe { mnemosyne_heap::numa::first_touch(bytes.as_mut_ptr().cast(), bytes.len()) };
}

/// Zero the first in-range byte of each intersected 4 KiB page, including
/// partial pages. This does not initialize the remaining bytes. Zero workers
/// or an empty range are a no-op. Scheduling does not guarantee placement.
///
/// # Safety
/// For nonempty work, the range must lie within one live allocation, have
/// length at most isize::MAX, and be exclusively writable until return.
/// The caller must permit destructive writes to the touched bytes.
pub unsafe fn first_touch_memory_parallel(ptr: *mut u8, size: usize, num_threads: usize) {
    if size == 0 || num_threads == 0 {
        return;
    }
    // SAFETY: the caller grants this exclusive range. Untouched bytes may
    // remain uninitialized. All worker borrows end before we return.
    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), size) };
    let prefix = ((PAGE_SIZE - ptr.addr() % PAGE_SIZE) % PAGE_SIZE).min(size);
    let (head, pages) = bytes.split_at_mut(prefix);
    if !head.is_empty() {
        touch(head);
    }
    if pages.is_empty() {
        return;
    }
    let count = pages.len().div_ceil(PAGE_SIZE);
    if num_threads == 1 || count == 1 {
        touch(pages);
        return;
    }
    // Rounding up by at most PAGE_SIZE - 1 fits usize since len <= isize::MAX.
    let stride = count.div_ceil(num_threads) * PAGE_SIZE;
    for_each_chunk_mut_with::<Parallel, _, _>(pages, stride, touch);
}
