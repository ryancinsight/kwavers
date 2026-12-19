//! Range-aware evaluation of the dispersion rational for a finite evaluated loss.
//! The rational fallback uses the canonical binary64 angular constant and
//! reduced tangent (or cotangent) factors, not an exact transcendental oracle.

use eunomia::FloatElement;
use kwavers_core::constants::numerical::TWO_PI;
use std::cmp::Ordering;
use std::f64::consts::FRAC_PI_2;

/// All inputs are validated positive finite base-unit values by the caller;
/// reduced exponent is in (0, 2) and is not 1.
#[inline]
pub(super) fn phase_speed(c: f64, loss: f64, f: f64, reduced: f64) -> f64 {
    // Close to an odd pole, use cotangent and multiply the numerator and
    // denominator by its magnitude instead of forming a large tangent.
    // Subtraction from 1 or 2 is exact in the respective neighborhoods.
    let (factor, reciprocal) = if reduced == 0.5 {
        (1.0, false)
    } else if reduced == 1.5 {
        (-1.0, false)
    } else if reduced <= 0.75 {
        // Keep a subnormal argument as a separate factor. tan(x)/x differs
        // from one by far less than binary64 resolution at this magnitude.
        if reduced < f64::MIN_POSITIVE {
            return rational(c, loss, f, reduced, false, true);
        }
        ((FRAC_PI_2 * reduced).tan(), false)
    } else if reduced < 1.25 {
        ((FRAC_PI_2 * (1.0 - reduced)).tan(), true)
    } else {
        ((FRAC_PI_2 * (reduced - 2.0)).tan(), false)
    };

    // In this operand window every intermediate and the final quotient
    // is normal, provided the denominator is not close to cancellation.
    // Ordinary inputs retain the inexpensive scalar evaluation.
    let window = |x: f64| ((x.to_bits() >> 52) & 0x7ff).wrapping_sub(960);
    if (window(c) | window(loss) | window(f) | window(factor)) < 128 {
        let correction = c * loss / (TWO_PI * f);
        let term = if reciprocal {
            correction / factor
        } else {
            correction * factor
        };
        let denominator = 1.0 + term;
        if denominator >= 0.5 {
            return c / denominator;
        }
    }
    rational(c, loss, f, factor, reciprocal, false)
}

// Cold exact-dyadic arithmetic. A has at most three binary64 factors,
// B at most four (only when the exponent is subnormal). The smallest
// B bit exponent is -3274, the largest A top exponent is below 1027.
// Conversely the smallest A exponent is above -1232 and the largest B
// top exponent is below 2051. Alignment and rounding need at most 4357
// bits, so 72 limbs (4608 bits) cover even the extreme exponent gaps.
// No allocation, no rounded intermediate denominator. This implementation
// is scoped to dispersion pending a public Eunomia rational primitive.
const LIMBS: usize = 72;

#[derive(Clone, Copy)]
struct UInt([u64; LIMBS]);

impl UInt {
    fn one() -> Self {
        let mut out = Self([0; LIMBS]);
        out.0[0] = 1;
        out
    }

    fn bits(&self) -> i32 {
        for (i, &word) in self.0.iter().enumerate().rev() {
            if word != 0 {
                return i as i32 * 64 + 64 - word.leading_zeros() as i32;
            }
        }
        0
    }

    fn multiply(&mut self, factor: u64) {
        let mut carry = 0_u128;
        for word in &mut self.0 {
            let product = u128::from(*word) * u128::from(factor) + carry;
            *word = product as u64;
            carry = product >> 64;
        }
        debug_assert_eq!(carry, 0);
    }

    fn shifted(&self, shift: i32) -> Self {
        debug_assert!(shift >= 0 && self.bits() + shift <= LIMBS as i32 * 64);
        let words = shift as usize / 64;
        let bits = shift as u32 % 64;
        let mut out = Self([0; LIMBS]);
        for (i, &word) in self.0.iter().enumerate() {
            if word == 0 {
                continue;
            }
            out.0[i + words] |= word << bits;
            if bits != 0 && word >> (64 - bits) != 0 {
                out.0[i + words + 1] |= word >> (64 - bits);
            }
        }
        out
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    fn add(&mut self, other: &Self) {
        let mut carry = false;
        for (a, b) in self.0.iter_mut().zip(other.0.iter().copied()) {
            let (sum, c1) = a.overflowing_add(b);
            let (sum, c2) = sum.overflowing_add(u64::from(carry));
            *a = sum;
            carry = c1 || c2;
        }
        debug_assert!(!carry);
    }

    fn subtract(&mut self, other: &Self) {
        let mut borrow = false;
        for (a, b) in self.0.iter_mut().zip(other.0.iter().copied()) {
            let (diff, b1) = a.overflowing_sub(b);
            let (diff, b2) = diff.overflowing_sub(u64::from(borrow));
            *a = diff;
            borrow = b1 || b2;
        }
        debug_assert!(!borrow);
    }
}

// Exact positive dyadic decomposition, including subnormal inputs.
fn significand(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    if exp == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_u64 << 52), exp - 1075)
    }
}

fn product(factors: &[f64]) -> (UInt, i32) {
    let mut value = UInt::one();
    let mut exp = 0;
    for &factor in factors {
        let (m, e) = significand(factor);
        value.multiply(m);
        exp += e;
    }
    (value, exp)
}

#[cold]
#[inline(never)]
fn rational(c: f64, loss: f64, f: f64, factor: f64, reciprocal: bool, tiny: bool) -> f64 {
    let (a, ea) = if reciprocal {
        product(&[TWO_PI, f, factor.abs()])
    } else {
        product(&[TWO_PI, f])
    };
    let (b, eb) = if reciprocal {
        product(&[c, loss])
    } else if tiny {
        product(&[c, loss, factor, FRAC_PI_2])
    } else {
        product(&[c, loss, factor.abs()])
    };
    let (mc, ec) = significand(c);
    let mut numerator = a;
    numerator.multiply(mc);

    let common = ea.min(eb);
    let mut denominator = a.shifted(ea - common);
    let b = b.shifted(eb - common);
    if factor.is_sign_negative() {
        if denominator.cmp(&b) != Ordering::Greater {
            return f64::NAN;
        }
        denominator.subtract(&b);
    } else {
        denominator.add(&b);
    }
    rounded_ratio(&mut numerator, &mut denominator, ea + ec - common)
}

// Round the exact positive rational once, ties to even, at its final
// binary64 quantum. Eunomia owns the final binary scaling operation.
fn rounded_ratio(n: &mut UInt, d: &mut UInt, e: i32) -> f64 {
    let mut k = n.bits() - d.bits();
    let cmp = if k >= 0 {
        n.cmp(&d.shifted(k))
    } else {
        n.shifted(-k).cmp(d)
    };
    if cmp == Ordering::Less {
        k -= 1;
    }
    let top = e + k;
    if top > 1023 {
        return f64::INFINITY;
    }
    if top < -1075 {
        return 0.0;
    }
    let quantum = (top - 52).max(-1074);
    let shift = e - quantum;
    if shift >= 0 {
        *n = n.shifted(shift);
    } else {
        *d = d.shifted(-shift);
    }
    let mut q = 0_u64;
    for bit in (0..=(n.bits() - d.bits())).rev() {
        let part = d.shifted(bit);
        if n.cmp(&part) != Ordering::Less {
            n.subtract(&part);
            q |= 1_u64 << bit;
        }
    }
    let cmp = n.shifted(1).cmp(d);
    if cmp == Ordering::Greater || (cmp == Ordering::Equal && q & 1 != 0) {
        q += 1;
    }
    FloatElement::scale_binary(q as f64, quantum)
}

#[cfg(test)]
mod tests {
    use super::phase_speed;

    #[test]
    fn adjacent_unit_pole_reference() {
        // mpmath 100 decimal digits, true pi, exact binary64 input values.
        // Kept here because PowerLawAbsorption::new rejects |y - 1.0| < 1e-12
        // when dispersion_correction is enabled (#1725).
        let cases = [
            (
                f64::from_bits(1.0_f64.to_bits() - 1),
                0.916_370_213_360_000_5,
            ),
            (
                f64::from_bits(1.0_f64.to_bits() + 1),
                1.047_812_748_218_245_5,
            ),
        ];
        for (reduced, expected) in cases {
            let got = phase_speed(1.0, 1e-16, 1.0, reduced);
            assert!(
                (got - expected).abs() <= 8.0 * f64::EPSILON * expected.abs(),
                "{got} != {expected}"
            );
        }
    }
}
