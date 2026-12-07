use leto::Array3;
use num_bigint::{BigInt, BigUint, Sign};

const FRACTION_BITS: usize = 52;
const FRACTION_MASK: u64 = (1 << FRACTION_BITS) - 1;
const UNIT_SHIFT: usize = 1074;
const BIN_SHIFT: usize = 10;
const BINS: usize = 2045 / BIN_SHIFT + 1;

/// The significand and bit shift in units of the smallest binary64 subnormal.
fn finite_parts(value: f64) -> Option<(u64, usize)> {
    let bits = value.to_bits();
    let exponent = ((bits >> FRACTION_BITS) & 0x7ff) as usize;
    let fraction = bits & FRACTION_MASK;
    match exponent {
        0 => Some((fraction, 0)),
        0x7ff => None,
        _ => Some((fraction | (1 << FRACTION_BITS), exponent - 1)),
    }
}

/// Integer exponent bins give an exact, order-independent reduction without
/// allocating per voxel. Each coefficient has at most 62 bits, so summing
/// even usize::MAX terms in a bin fits i128 on supported targets.
pub(super) fn sums<const BASELINE: bool>(field: &Array3<f64>) -> Option<(BigInt, BigUint, f64)> {
    let mut signed_bins = [0i128; BINS];
    let mut absolute_bins = [0i128; BINS];
    let mut magnitude = 0.0_f64;
    for &value in field.iter() {
        let (significand, shift) = finite_parts(value)?;
        let bin = shift / BIN_SHIFT;
        let coefficient = i128::from(significand) << (shift % BIN_SHIFT);
        signed_bins[bin] += if value.is_sign_negative() {
            -coefficient
        } else {
            coefficient
        };
        if BASELINE {
            absolute_bins[bin] += coefficient;
            magnitude = magnitude.max(value.abs());
        }
    }
    let reduce = |bins: [i128; BINS]| {
        bins.into_iter()
            .enumerate()
            .filter(|&(_, coefficient)| coefficient != 0)
            .map(|(bin, coefficient)| BigInt::from(coefficient) << (bin * BIN_SHIFT))
            .sum::<BigInt>()
    };
    let absolute_sum = if BASELINE {
        reduce(absolute_bins).into_parts().1
    } else {
        BigUint::ZERO
    };
    Some((reduce(signed_bins), absolute_sum, magnitude))
}

pub(super) fn normalization_scale(net: &BigInt, l1: BigUint) -> BigUint {
    let (significand, shift) = finite_parts(1e-15).expect("finite cancellation cutoff");
    if (net.magnitude() << (UNIT_SHIFT - shift)) <= &l1 * significand {
        l1
    } else {
        net.magnitude().clone()
    }
}

pub(super) fn integral(sum: &BigInt, volume: f64) -> f64 {
    let (significand, shift) = finite_parts(volume).expect("validated finite volume");
    let numerator = sum.magnitude() * significand;
    let denominator = BigUint::from(1u8) << (2 * UNIT_SHIFT - shift);
    let absolute = quotient(&numerator, &denominator, false);
    if sum.sign() == Sign::Minus {
        -absolute
    } else {
        absolute
    }
}

pub(super) fn relative_error(drift: &BigUint, scale: &BigUint) -> f64 {
    if *scale == BigUint::ZERO {
        if *drift == BigUint::ZERO {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        quotient(drift, scale, true)
    }
}

/// Quantize once at the output exponent. Integrals round to nearest even.
/// Ratios round upward so comparison with any f64 tolerance preserves both
/// positive underflow and the distinction between exactly MAX and above MAX.
fn quotient(numerator: &BigUint, denominator: &BigUint, round_up: bool) -> f64 {
    if *numerator == BigUint::ZERO {
        return 0.0;
    }
    let exponent = numerator.bits() as isize - denominator.bits() as isize;
    let below_power_of_two = if exponent < 0 {
        &(numerator << exponent.unsigned_abs()) < denominator
    } else {
        numerator < &(denominator << exponent as usize)
    };
    let exponent = exponent - isize::from(below_power_of_two);
    if exponent > 1023 {
        return f64::INFINITY;
    }
    let quantum = (exponent - FRACTION_BITS as isize).max(-(UNIT_SHIFT as isize));
    let (numerator, denominator) = if quantum < 0 {
        (numerator << quantum.unsigned_abs(), denominator.clone())
    } else {
        (numerator.clone(), denominator << quantum as usize)
    };
    let integer = &numerator / &denominator;
    let remainder = numerator - &integer * &denominator;
    let mut significand = integer.iter_u64_digits().next().unwrap_or(0);
    let increment = if round_up {
        remainder != BigUint::ZERO
    } else {
        let doubled = remainder << 1usize;
        doubled > denominator || (doubled == denominator && significand & 1 == 1)
    };
    significand += u64::from(increment);
    // At 2^-1074 the significand is already the low binary64 encoding.
    // At larger exponents its implicit leading bit increments the exponent.
    f64::from_bits((((quantum + UNIT_SHIFT as isize) as u64) << FRACTION_BITS) + significand)
}
