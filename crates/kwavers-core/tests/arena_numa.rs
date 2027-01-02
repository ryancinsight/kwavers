use kwavers_core::arena::{
    first_touch_memory_parallel, ArenaLayoutNumaPolicy, NumaAwareAllocator, PAGE_SIZE,
};
use kwavers_core::error::KwaversResult;

#[test]
fn typed_initialization() -> KwaversResult<()> {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct NonZero(std::num::NonZeroU8);
    impl Default for NonZero {
        fn default() -> Self {
            Self(std::num::NonZeroU8::MIN)
        }
    }
    let mut allocator = NumaAwareAllocator::default();
    let values = allocator.allocate_initialized::<NonZero>(if cfg!(miri) { 7 } else { 131_079 })?;
    assert!(values.iter().all(|v| *v == NonZero::default()));
    let mut buf = [99u16; 64];
    NumaAwareAllocator::with_policy(ArenaLayoutNumaPolicy::None).first_touch_parallel(&mut buf);
    assert_eq!(buf, [99; 64]);
    allocator.first_touch_parallel(&mut buf);
    assert_eq!(buf, [0; 64]);
    allocator.first_touch_parallel::<u8>(&mut []);
    Ok(())
}

#[test]
fn page_coverage_with_canaries() {
    let cases = &[
        (1, 0, 4),
        (3, 1, 9),
        (1, 31, 1),
        (0, PAGE_SIZE, 2),
        (PAGE_SIZE - 1, 2, 1),
        (5, PAGE_SIZE + 3, 0),
        (0, PAGE_SIZE + 1, usize::MAX),
        (17, 5 * PAGE_SIZE + 1, 3),
    ];
    for &(skew, size, workers) in cases {
        let mut v = vec![0xa5u8; size + 3 * PAGE_SIZE];
        let base = v.as_mut_ptr();
        let offset = PAGE_SIZE - base.addr() % PAGE_SIZE + skew;
        let p = base.wrapping_add(offset);
        // SAFETY: exclusive subslice with accessible canaries on either side.
        unsafe { first_touch_memory_parallel(p, size, workers) };
        let mut expected = vec![0xa5; v.len()];
        if workers != 0 && size != 0 {
            expected[offset] = 0;
            for i in ((offset + PAGE_SIZE - skew)..offset + size).step_by(PAGE_SIZE) {
                expected[i] = 0;
            }
        }
        assert!(v == expected, "skew {skew}, size {size}, workers {workers}");
    }
    #[cfg(miri)]
    {
        let pool = moirai_executor::global();
        moirai_core::executor::ExecutorControl::shutdown(pool);
        pool.join().expect("join first-touch workers");
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
fn reject_bad_mask_before_binding() {
    use kwavers_core::arena::{set_thread_affinity, ThreadAffinity};
    #[cfg(target_os = "linux")]
    let limit = libc::CPU_SETSIZE as usize;
    #[cfg(target_os = "windows")]
    let limit = usize::BITS as usize;
    for ids in [vec![], vec![limit], vec![0, limit], vec![usize::MAX]] {
        assert!(set_thread_affinity(&ThreadAffinity::for_cpus(ids)).is_err());
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
#[test]
fn linux_binding_readback_and_restore() -> Result<(), Box<dyn std::error::Error>> {
    use kwavers_core::arena::{set_thread_affinity, ThreadAffinity};
    let before = themis::current_thread_affinity()?;
    let cpu = before
        .processors()
        .find(|&n| (n as usize) < libc::CPU_SETSIZE as usize)
        .expect("allowed processor");
    set_thread_affinity(&ThreadAffinity::for_cpus(vec![cpu as usize]))?;
    let check = (|| -> Result<_, Box<dyn std::error::Error>> {
        set_thread_affinity(&ThreadAffinity::unrestricted())?;
        Ok(themis::current_thread_affinity()?)
    })();
    themis::bind_current_thread_to(&before)?;
    let during = check?;
    assert!(during.contains(cpu));
    assert_eq!(during.len(), 1);
    assert_eq!(themis::current_thread_affinity()?, before);
    Ok(())
}
