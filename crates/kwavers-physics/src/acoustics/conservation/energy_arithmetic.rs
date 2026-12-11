//! Bounded intermediate arithmetic shared by acoustic energy diagnostics.

use core::cmp::Ordering;
use eunomia::FloatElement;

/// Binary scaling separates range from significand arithmetic.
#[derive(Clone, Copy)]
pub(super) struct BinaryFactor {
    pub significand: f64,
    pub exponent: i32,
}

impl BinaryFactor {
    pub(super) fn new(value: f64) -> Option<Self> {
        let exponent = value.binary_exponent()?;
        Some(Self {
            significand: value.scale_binary(-exponent),
            exponent,
        })
    }
}

/// The common pressure-energy law, with a unit measure for energy density
/// or a cell measure for an integral. It also accepts normalized factors.
#[inline]
pub(super) fn potential_energy(p: f64, rho: f64, c: f64, measure: f64) -> f64 {
    (p * p * measure) / (2.0 * rho * c * c)
}

/// Positive sum accumulated in a wider exponent range. Rebase when a new
/// largest exponent arrives and retain the lost low part with Neumaier's
/// update. This is compensated, not an exact correctly rounded reduction.
#[derive(Default)]
pub(super) struct PositiveEnergySum {
    exponent: Option<i32>,
    sum: f64,
    correction: f64,
    lost_positive: bool,
    lost_negative: bool,
}

impl PositiveEnergySum {
    pub(super) fn add(&mut self, value: BinaryFactor) {
        let exponent = self.exponent.unwrap_or(value.exponent);
        let next_exponent = exponent.max(value.exponent);
        if next_exponent > exponent {
            let shift = exponent - next_exponent;
            self.sum = self.align(self.sum, shift);
            self.correction = self.align(self.correction, shift);
        }
        self.exponent = Some(next_exponent);
        let x = self.align(value.significand, value.exponent - next_exponent);
        let next = self.sum + x;
        self.correction += if self.sum >= x {
            (self.sum - next) + x
        } else {
            (x - next) + self.sum
        };
        self.sum = next;
    }

    // Subnormal alignment can discard a contribution below the current
    // significand range. Remember its sign for a final exact midpoint.
    fn align(&mut self, value: f64, shift: i32) -> f64 {
        let aligned = value.scale_binary(shift);
        if shift < 0 && !aligned.is_normal() {
            let restored = aligned.scale_binary(-shift);
            self.lost_positive |= value > restored;
            self.lost_negative |= value < restored;
        }
        aligned
    }

    pub(super) fn finish(mut self) -> Option<f64> {
        let Some(exponent) = self.exponent else {
            return Some(0.0);
        };
        let high = self.sum + self.correction;
        let energy = high.scale_binary(exponent);
        if energy > f64::MIN_POSITIVE {
            return energy.is_finite().then_some(energy);
        }

        // TwoSum preserves the low term which a rounded add before scalbn
        // would discard at a subnormal midpoint. Round in exact quanta of
        // the smallest subnormal first, then rescale the integer once.
        let part = high - self.sum;
        let residual = (self.sum - (high - part)) + (self.correction - part);
        let to_quanta = exponent + 1074;
        let high = high.scale_binary(to_quanta);
        let low = self.align(residual, to_quanta);
        let mut quanta = high.round_ties_even();
        let distance = high - quanta;
        let odd = quanta % 2.0 != 0.0;
        let compare = |boundary| match low.partial_cmp(&boundary)? {
            Ordering::Equal => match (self.lost_positive, self.lost_negative) {
                (true, false) => Some(Ordering::Greater),
                (false, true) => Some(Ordering::Less),
                (false, false) => Some(Ordering::Equal),
                (true, true) => None,
            },
            otherwise => Some(otherwise),
        };
        let upper = compare(0.5 - distance)?;
        let lower = compare(-0.5 - distance)?;
        if upper == Ordering::Greater || (odd && upper == Ordering::Equal) {
            quanta += 1.0;
        } else if lower == Ordering::Less || (odd && lower == Ordering::Equal) {
            quanta -= 1.0;
        }
        (quanta > 0.0).then(|| quanta.scale_binary(-1074))
    }
}
