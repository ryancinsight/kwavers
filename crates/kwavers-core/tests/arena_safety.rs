//! Safety contracts for the public arena entry points.
use kwavers_core::arena::{ArenaConfig, BumpAllocator, FieldArena, ThreadLocalArena};
use kwavers_core::error::KwaversResult;

#[test]
fn layout_rejection_and_cursor_atomicity() -> KwaversResult<()> {
    for mut cfg in [
        ArenaConfig::for_3d_fields(usize::MAX, 2, 3, 2),
        ArenaConfig::for_2d_fields(0, 1, 1),
        ArenaConfig::for_2d_fields(1, 1, usize::MAX),
    ] {
        assert!(FieldArena::new(cfg.clone()).is_err());
        cfg.field_size = 1;
        cfg.element_size = 1;
        assert!(FieldArena::new(cfg).is_err());
    }
    assert!(BumpAllocator::new(0).is_err());
    let bump = BumpAllocator::new(256)?;
    let start = bump.allocate(1, 1)?;
    for (n, a) in [
        (8, 0),
        (8, 3),
        (usize::MAX, 64),
        (0, 8),
        (8, usize::MAX / 2 + 1),
        (193, 64),
    ] {
        assert!(bump.allocate(n, a).is_err());
        assert_eq!(bump.used_bytes(), 1);
    }
    let p = bump.allocate(192, 64)?;
    assert_eq!(p.as_ptr(), start.as_ptr().wrapping_add(64));
    assert_eq!(p.as_ptr().align_offset(64), 0);
    assert_eq!(bump.used_bytes(), 256);
    Ok(())
}

#[test]
fn fields_start_clear_even_after_dirty_drop() -> KwaversResult<()> {
    let sizes: &[usize] = if cfg!(miri) { &[9] } else { &[9, 524_303] };
    for &n in sizes {
        for _ in 0..3 {
            let mut fields = FieldArena::new(ArenaConfig::for_2d_fields(n, 1, 2))?;
            for _ in 0..2 {
                let x = fields.allocate_field()?;
                assert!(x.iter().all(|v| v.to_bits() == 0));
                x.fill(-13.0);
            }
            assert!(fields.allocate_field().is_err());
            assert_eq!(fields.stats().total_memory_bytes, n * 16);
        }
    }
    Ok(())
}

#[test]
fn guard_pins_disjoint_storage_and_releases_clean_slot() -> KwaversResult<()> {
    let arena = ThreadLocalArena::new(ArenaConfig::for_2d_fields(13, 1, 2))?;
    let mut a = arena.allocate_field()?;
    let mut b = arena.clone().allocate_field()?;
    assert!(arena.allocate_field().is_err());
    let keep = b.field().expect("live slot");
    keep.fill(8.0);
    a.field().expect("live slot").fill(5.0);
    drop(a);
    assert_eq!(arena.stats().allocated_fields, 1);
    let mut c = arena.allocate_field()?;
    let reuse = c.field().expect("recycled slot");
    assert_eq!(reuse, &[0.0; 13]);
    drop(arena);
    reuse[0] = 7.0;
    assert_eq!(keep, &[8.0; 13]);
    assert_eq!(reuse[0], 7.0);
    assert!(c.field().is_none());
    Ok(())
}
