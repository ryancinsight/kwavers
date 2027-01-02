use kwavers_core::arena::{ArenaConfig, BumpAllocator, FieldArena, ScopedArena, ThreadLocalArena};
use mnemosyne::counting::{measure, CountingAllocator};
use std::ffi::c_void;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
#[global_allocator]
static GLOBAL: CountingAllocator<mnemosyne::Mnemosyne> =
    CountingAllocator::new(mnemosyne::Mnemosyne);
const N: usize = 524_303;
const BYTES: usize = N * 16;
static ADDRESS: AtomicUsize = AtomicUsize::new(0);
static ALLOC: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);
unsafe extern "C" fn acq(p: *mut c_void, n: usize) {
    if n == BYTES {
        ADDRESS.store(p.addr(), SeqCst);
        ALLOC.fetch_add(1, SeqCst);
    }
}
unsafe extern "C" fn rel(p: *mut c_void, n: usize) {
    if n >= BYTES && p.addr() == ADDRESS.load(SeqCst) {
        FREE.fetch_add(1, SeqCst);
    }
}
fn main() {
    let mut same = 0;
    let mut prev = 0;
    mnemosyne::register_alloc_hook(Some(acq));
    mnemosyne::register_free_hook(Some(rel));
    for _ in 0..8 {
        let mut arena = FieldArena::new(ArenaConfig::for_2d_fields(N, 1, 2)).unwrap();
        for index in 0..2 {
            let field = arena.allocate_field().unwrap();
            if index == 0 {
                let addr = field.as_ptr().addr();
                assert_eq!(addr, ADDRESS.load(SeqCst));
                if addr == prev {
                    same += 1;
                }
                prev = addr;
            }
            assert!(field.iter().all(|v| v.to_bits() == 0));
            field.fill(black_box(-132.25));
            black_box(&*field);
        }
    }
    mnemosyne::register_alloc_hook(None);
    mnemosyne::register_free_hook(None);
    println!(
        "{BYTES} bytes per slab, {} acquisitions, {} releases, {same}/7 consecutive address reuses",
        ALLOC.load(SeqCst),
        FREE.load(SeqCst)
    );
    assert_eq!((ALLOC.load(SeqCst), FREE.load(SeqCst)), (8, 8));
    let cfg = ArenaConfig::for_2d_fields(128, 1, 32);
    let (mut direct, meta) = measure(|| FieldArena::new(cfg.clone()).unwrap());
    let mut scoped = ScopedArena::new(cfg.clone()).unwrap();
    let local = ThreadLocalArena::new(cfg).unwrap();
    let bump = BumpAllocator::new(1 << 16).unwrap();
    let ((), holds) = measure(|| {
        for _ in 0..32 {
            black_box(direct.allocate_field().unwrap());
            black_box(scoped.alloc_field().unwrap());
            let mut g = local.allocate_field().unwrap();
            black_box(g.field().unwrap());
            bump.reset();
            for _ in 0..128 {
                black_box(bump.allocate(7, 64).unwrap());
            }
        }
    });
    println!("additional global allocation traffic during direct construction {meta:?}");
    println!("global allocation traffic in successful loan and bump paths {holds:?}");
    assert_eq!(holds, Default::default());
    assert_eq!(meta, Default::default());
    for &used in &[0, 1, 8] {
        let cfg = ArenaConfig::for_2d_fields(131072, 1, 8);
        let mut ns = vec![];
        for _ in 0..25 {
            let t = std::time::Instant::now();
            for _ in 0..40 {
                let mut x = FieldArena::new(black_box(cfg.clone())).unwrap();
                for _ in 0..used {
                    black_box(x.allocate_field().unwrap());
                }
                black_box(x);
            }
            ns.push(t.elapsed().as_nanos() / 40);
        }
        ns.sort_unstable();
        println!(
            "8 MiB, {used} fields requested, median {} ns, samples {ns:?}",
            ns[12]
        );
    }
}
