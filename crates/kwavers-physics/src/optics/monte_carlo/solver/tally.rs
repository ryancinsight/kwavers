use aequitas::systems::si::quantities::{Dimensionless, Length};
use hyperion_photon_mc::transport::{Cell, Material, Observer};

/// Per-worker non-atomic tally buffer reduced deterministically after transport.
pub(super) struct LocalTally {
    pub shape: Cell,
    pub absorbed: Vec<f64>,
    pub fluence: Vec<f64>,
    pub reflected_weight: f64,
}

impl LocalTally {
    pub(super) fn new(shape: Cell, total_voxels: usize) -> Self {
        Self {
            shape,
            absorbed: vec![0.0; total_voxels],
            fluence: vec![0.0; total_voxels],
            reflected_weight: 0.0,
        }
    }

    fn index(&self, [i, j, k]: Cell) -> usize {
        (k * self.shape[1] + j) * self.shape[0] + i
    }

    pub(super) fn merge_from(&mut self, other: &Self) {
        for (dst, src) in self.absorbed.iter_mut().zip(&other.absorbed) {
            *dst += *src;
        }
        for (dst, src) in self.fluence.iter_mut().zip(&other.fluence) {
            *dst += *src;
        }
        self.reflected_weight += other.reflected_weight;
    }

    pub(super) fn scale_in_place(&mut self, scale: f64) {
        for value in &mut self.absorbed {
            *value *= scale;
        }
        for value in &mut self.fluence {
            *value *= scale;
        }
    }
}

impl Observer for LocalTally {
    fn segment(&mut self, c: Cell, _: Material, d: Length, w: Dimensionless) {
        let idx = self.index(c);
        self.fluence[idx] += (w * d).into_base();
    }

    fn absorb(&mut self, c: Cell, w: Dimensionless) {
        let idx = self.index(c);
        self.absorbed[idx] += w.into_base();
    }
}
