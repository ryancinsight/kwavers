//! Thread-local field loans. Slots and storage have separate lifetimes.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use super::field_arena::{exhausted, ArenaConfig, ArenaStats, FieldArena};
use crate::error::KwaversResult;

struct Slots {
    live: Vec<bool>,
    count: usize,
}

/// An exclusive slot reservation. Keeps the bytes alive even if the last
/// arena handle is dropped while a slice is outstanding.
#[allow(missing_debug_implementations)]
pub struct ThreadLocalFieldGuard {
    storage: Rc<FieldArena>,
    slots: Weak<RefCell<Slots>>,
    index: usize,
}

impl ThreadLocalFieldGuard {
    /// Returns None after the last arena handle is dropped. Existing
    /// slices remain valid for their full borrow of the guard.
    pub fn field(&mut self) -> Option<&mut [f64]> {
        self.slots.upgrade()?;
        // SAFETY: this guard owns the only reservation for this in-bounds
        // initialized slot and retains the slab for the entire borrow.
        Some(unsafe { &mut *self.storage.slot(self.index) })
    }
}

impl Drop for ThreadLocalFieldGuard {
    fn drop(&mut self) {
        if let Some(slots) = self.slots.upgrade() {
            let mut slots = slots.borrow_mut();
            slots.live[self.index] = false;
            slots.count -= 1;
        }
    }
}

/// Shared arena handles with individually recyclable field slots.
#[derive(Clone)]
#[allow(missing_debug_implementations)]
pub struct ThreadLocalArena {
    storage: Rc<FieldArena>,
    slots: Rc<RefCell<Slots>>,
}

impl ThreadLocalArena {
    /// Create a thread-local arena.
    ///
    /// # Errors
    /// Propagates field layout or allocation failure.
    pub fn new(config: ArenaConfig) -> KwaversResult<Self> {
        let storage = Rc::new(FieldArena::new(config)?);
        let live = vec![false; storage.config.max_fields];
        Ok(Self {
            storage,
            slots: Rc::new(RefCell::new(Slots { live, count: 0 })),
        })
    }

    /// Reserve one cleared field until guard drop.
    ///
    /// # Errors
    /// Returns an error if all slots are occupied.
    pub fn allocate_field(&self) -> KwaversResult<ThreadLocalFieldGuard> {
        let mut slots = self.slots.borrow_mut();
        let index = slots
            .live
            .iter()
            .position(|&used| !used)
            .ok_or_else(exhausted)?;
        slots.live[index] = true;
        slots.count += 1;
        // SAFETY: only this new guard has reserved this in-range slot.
        unsafe { self.storage.initialize_slot(index) };

        Ok(ThreadLocalFieldGuard {
            storage: Rc::clone(&self.storage),
            slots: Rc::downgrade(&self.slots),
            index,
        })
    }

    /// Snapshot of current allocation statistics.
    #[must_use]
    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            allocated_fields: self.slots.borrow().count,
            ..self.storage.stats()
        }
    }
}
