use aequitas_photon::systems::si::quantities::{Dimensionless, Length};
use hyperion_photon_mc::transport::{Cell, Material, Observer};
use std::sync::atomic::{AtomicU64, Ordering};
pub(super) struct Fields<'a> {
    pub shape: Cell,
    pub absorbed: &'a [AtomicU64],
    pub fluence: &'a [AtomicU64],
}
impl Fields<'_> {
    fn index(&self, [i, j, k]: Cell) -> usize {
        (k * self.shape[1] + j) * self.shape[0] + i
    }
}
impl Observer for Fields<'_> {
    fn segment(&mut self, c: Cell, _: Material, d: Length, w: Dimensionless) {
        atomic_add(&self.fluence[self.index(c)], (w * d).into_base());
    }
    fn absorb(&mut self, c: Cell, w: Dimensionless) {
        atomic_add(&self.absorbed[self.index(c)], w.into_base());
    }
}
/// Atomic add for f64 (using bits as u64)
pub(super) fn atomic_add(atomic: &AtomicU64, value: f64) {
    let mut old = atomic.load(Ordering::Relaxed);
    loop {
        let old_f64 = f64::from_bits(old);
        let new_f64 = old_f64 + value;
        let new = new_f64.to_bits();

        match atomic.compare_exchange_weak(old, new, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(x) => old = x,
        }
    }
}
