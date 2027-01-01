//! Per-thread allocation contracts for forward and inverse solvers.
use mnemosyne::counting::CountingAllocator;
use mnemosyne::Mnemosyne;

#[global_allocator]
static GLOBAL: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

mod allocation;
