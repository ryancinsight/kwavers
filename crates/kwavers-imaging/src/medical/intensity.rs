//! Shared reduction for decoded medical intensity samples.

/// The empty interval is the identity for ordered min/max. Once a NaN
/// arrives both comparisons against the stored NaN remain false, so no
/// later finite sample can hide it. Infinity stays at the corresponding
/// endpoint. The modality owns the admissible bounds.
pub(super) struct IntensityRange {
    min: f64,
    max: f64,
}

impl IntensityRange {
    pub(super) const fn empty() -> Self {
        Self {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    #[inline]
    pub(super) fn include(&mut self, value: f64) {
        if value.is_nan() {
            self.min = value;
            self.max = value;
        } else {
            if value < self.min {
                self.min = value;
            }
            if value > self.max {
                self.max = value;
            }
        }
    }

    pub(super) const fn endpoints(self) -> (f64, f64) {
        (self.min, self.max)
    }
}
