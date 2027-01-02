//! Single owner for storage obtained directly from the Mnemosyne facade.
//! The layout travels with the allocation. Only Mnemosyne reads segment metadata.

use crate::error::{KwaversError, KwaversResult, SystemError};
use mnemosyne::Mnemosyne;
use std::alloc::{GlobalAlloc, Layout};
use std::ptr::NonNull;

#[derive(Debug)]
pub(super) struct Block {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl Block {
    pub(super) fn new(bytes: usize, align: usize) -> KwaversResult<Self> {
        let failure = || {
            KwaversError::System(SystemError::MemoryAllocation {
                requested_bytes: bytes,
                reason: "Invalid arena layout or Mnemosyne allocation failure".to_owned(),
            })
        };
        if bytes == 0 {
            return Err(failure());
        }
        let layout = Layout::from_size_align(bytes, align).map_err(|_| failure())?;
        // SAFETY: nonempty validated layout. Check for failure before use.
        let raw = unsafe { Mnemosyne.alloc(layout) };
        Ok(Self {
            ptr: NonNull::new(raw).ok_or_else(failure)?,
            layout,
        })
    }

    pub(super) fn ptr(&self) -> NonNull<u8> {
        self.ptr
    }
    pub(super) fn len(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: unique owner, same allocator and exact original layout.
        unsafe { Mnemosyne.dealloc(self.ptr.as_ptr(), self.layout) };
    }
}
