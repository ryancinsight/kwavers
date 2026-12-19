//! Tests for the `units` slice: the `Nm` integer-length newtype (remaining tests for the retiring
//! `Float<U>` helpers were removed alongside `arithmetic` and `factories` in #1817).

use super::*;

#[test]
fn nm_mm_roundtrip_is_exact_at_micron() {
    assert_eq!(Nm::from_mm(1.27), Nm(1_270_000));
    assert_eq!(Nm(1_270_000).to_mm(), 1.27);
}

#[test]
fn nm_arithmetic_works() {
    let a = Nm::from_mm(2.5);
    let b = Nm::from_mm(1.5);
    assert_eq!(a + b, Nm::from_mm(4.0));
    assert_eq!(a - b, Nm::from_mm(1.0));
    assert_eq!(b * 3, Nm::from_mm(4.5));
    assert_eq!(-b, Nm(-1_500_000));
    assert_eq!(b.abs(), Nm::from_mm(1.5));
}
