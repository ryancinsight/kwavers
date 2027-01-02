use kwavers_core::arena::{first_touch_memory_parallel, ArenaConfig, BumpAllocator, FieldArena};
use std::{hint::black_box, time::Instant};
fn measure(label: &str, n: usize, mut op: impl FnMut()) {
    for _ in 0..3 {
        op();
    }
    for i in 0..15 {
        let now = Instant::now();
        for _ in 0..n {
            op();
        }
        println!("{label},{i},{}", now.elapsed().as_nanos() as f64 / n as f64);
    }
}
fn main() {
    let arena = BumpAllocator::new(1 << 20).unwrap();
    measure("bump_4096", 100, || {
        arena.reset();
        for _ in 0..4096 {
            black_box(arena.allocate(black_box(89), black_box(64)).unwrap());
        }
        black_box(arena.used_bytes());
    });
    for (bytes, n) in [(4096, 2000), (8 << 20, 60)] {
        let cfg = ArenaConfig::for_2d_fields(bytes / 64, 1, 8);
        measure(&format!("create_drop_{bytes}"), n, || {
            black_box(FieldArena::new(black_box(cfg.clone())).unwrap());
        });
    }
    let mut v = vec![1u8; (8 << 20) + 4096];
    let p = v.as_mut_ptr();
    let aligned = unsafe { p.add(p.align_offset(4096)) };
    for (size, n) in [(4096, 2000), (8 << 20, 100)] {
        measure(&format!("touch_{size}"), n, || unsafe {
            first_touch_memory_parallel(black_box(aligned), size, 4);
        });
    }
}
